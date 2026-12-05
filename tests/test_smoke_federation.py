"""End-to-end: a tiny Federation with Patient-level DP on synthetic data writes a valid results file.

Starts Flower's simulation engine (Ray), so it takes ~30 s. Marked `slow`; CI runs
`pytest -m "not slow"`.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from fedmed import results
from fedmed.model import Net, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_tiny_federation_writes_a_results_file(tmp_path: Path) -> None:
    flwr = shutil.which("flwr")
    assert flwr is not None, "flwr CLI not found; run the tests with `uv run`"
    run_config = (
        f'dataset="synthetic" num-hospitals=2 num-rounds=3 epsilon=4.0 runs-dir="{tmp_path.as_posix()}"'
    )
    env = os.environ | {"PYTHONUTF8": "1", "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1"}
    completed = subprocess.run(
        [
            flwr,
            "run",
            ".",
            "--stream",
            "--run-config",
            run_config,
            "--federation-config",
            "num-supernodes=2 client-resources-num-cpus=2",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = completed.stdout[-3000:] + completed.stderr[-3000:]
    assert completed.returncode == 0, output

    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1, output
    run = results.read(files[0])
    assert run.config["dataset"] == "synthetic"
    assert [r.round for r in run.rounds] == [0, 1, 2, 3]
    assert run.rounds[-1].global_accuracy > run.rounds[0].global_accuracy

    # Each Hospital's Privacy accountant persists across Rounds: spent epsilon grows
    # every Round (it never resets) and ends just under the budget.
    for hospital in ("0", "1"):
        spent = [r.hospital_epsilon[hospital] for r in run.rounds[1:]]
        assert spent == sorted(spent)
        assert len(set(spent)) == len(spent)
        assert 3.9 <= spent[-1] <= 4.0
    assert set(run.hospital_noise_multiplier) == {"0", "1"}

    # Communication volume is recorded for every Hospital in every training Round.
    assert run.rounds[0].uplink_bytes == {}
    assert run.rounds[0].downlink_bytes == {}
    model_bytes = 4 * count_parameters(Net())
    for record in run.rounds[1:]:
        assert set(record.uplink_bytes) == set(record.downlink_bytes) == {"0", "1"}
        for hospital in ("0", "1"):
            assert model_bytes < record.uplink_bytes[hospital] < 1.02 * model_bytes
            assert model_bytes < record.downlink_bytes[hospital] < 1.02 * model_bytes

    # Energy covers the whole training run.
    assert run.energy is not None
    assert run.energy.total_kwh > 0
