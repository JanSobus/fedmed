"""The Server: coordinates the Rounds, evaluates the shared model and writes the results file."""

from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import torch
from flwr.app import ArrayRecord, Context, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp

from fedmed import results
from fedmed.data import load
from fedmed.energy import measure
from fedmed.federation.communication import MeasuredFedAvg, MeasuredFedProx
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import evaluate

app = ServerApp()


class _StrategyArgs(TypedDict):
    """Arguments shared by FedAvg and FedProx: every Hospital trains and evaluates every Round."""

    fraction_train: float
    fraction_evaluate: float
    min_train_nodes: int
    min_evaluate_nodes: int
    min_available_nodes: int
    train_metrics_aggr_fn: Callable[[list[RecordDict], str], MetricRecord]
    evaluate_metrics_aggr_fn: Callable[[list[RecordDict], str], MetricRecord]


@app.main()
def main(grid: Grid, context: Context) -> None:
    settings = RunSettings.from_context(context)
    torch.manual_seed(settings.seed)  # pyright: ignore[reportUnknownMemberType]

    # Loading the test set here also downloads the dataset once, before any
    # Hospital starts, so parallel Hospitals never race to download it.
    test_loader = load(settings.dataset, "test").loader(512, shuffle=False)
    load(settings.dataset, "train")

    config = {"kind": "federation", **{k: v for k, v in context.run_config.items() if k != "runs-dir"}}
    run = results.RunResult(config=config)

    # Within a Round, Flower runs Hospital training, then the Hospitals' evaluation, then
    # the Server's own evaluation. Per-Hospital numbers are collected along the way and
    # attached to the Round's record by the Server's evaluation.
    hospital_accuracy: dict[str, float] = {}
    hospital_epsilon: dict[str, float] = {}

    def collect_training_metrics(replies: list[RecordDict], weighting_key: str) -> MetricRecord:
        hospital_epsilon.clear()
        loss = 0.0
        weight = 0.0
        for reply in replies:
            m = reply.metric_records["metrics"]
            hospital, n = str(m["hospital"]), float(m[weighting_key])  # pyright: ignore[reportArgumentType]
            loss += float(m["train-loss"]) * n  # pyright: ignore[reportArgumentType]
            weight += n
            if "epsilon" in m:
                hospital_epsilon[hospital] = float(m["epsilon"])  # pyright: ignore[reportArgumentType]
                run.hospital_noise_multiplier[hospital] = float(m["noise-multiplier"])  # pyright: ignore[reportArgumentType]
        return MetricRecord({"train-loss": loss / max(weight, 1.0)})

    def collect_hospital_accuracy(replies: list[RecordDict], weighting_key: str) -> MetricRecord:
        hospital_accuracy.clear()
        total = 0.0
        weight = 0.0
        for reply in replies:
            m = reply.metric_records["metrics"]
            acc, n = float(m["accuracy"]), float(m[weighting_key])  # pyright: ignore[reportArgumentType]
            hospital_accuracy[str(m["hospital"])] = acc
            total += acc * n
            weight += n
        return MetricRecord({"accuracy": total / max(weight, 1.0)})

    def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = Net()
        model.load_state_dict(arrays.to_torch_state_dict())
        ev = evaluate(model, test_loader)
        traffic = strategy.meter.last_round  # this Round's training traffic (None before Round 1)
        strategy.meter.last_round = None
        run.rounds.append(
            results.RoundRecord(
                round=server_round,
                global_accuracy=ev.accuracy,
                global_loss=ev.loss,
                class_accuracy={str(c): a for c, a in ev.class_accuracy.items()},
                hospital_accuracy=dict(sorted(hospital_accuracy.items())),
                hospital_epsilon=dict(sorted(hospital_epsilon.items())),
                downlink_bytes=traffic.downlink if traffic else {},
                uplink_bytes=traffic.uplink if traffic else {},
            )
        )
        hospital_accuracy.clear()
        hospital_epsilon.clear()
        return MetricRecord({"accuracy": ev.accuracy, "loss": ev.loss})

    common = _StrategyArgs(
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_train_nodes=settings.num_hospitals,
        min_evaluate_nodes=settings.num_hospitals,
        min_available_nodes=settings.num_hospitals,
        train_metrics_aggr_fn=collect_training_metrics,
        evaluate_metrics_aggr_fn=collect_hospital_accuracy,
    )
    strategy = (
        MeasuredFedProx(proximal_mu=settings.proximal_mu, **common)
        if settings.strategy == "fedprox"
        else MeasuredFedAvg(**common)
    )
    with measure() as measured:
        strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(Net().state_dict()),
            num_rounds=settings.num_rounds,
            evaluate_fn=global_evaluate,
        )
    run.energy = measured.energy

    path = Path(settings.runs_dir).expanduser().resolve() / f"{results.run_name(config)}.json"
    results.write(run, path)
    print(f"Results written to {path}")
