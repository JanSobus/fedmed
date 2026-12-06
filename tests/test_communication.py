import numpy as np
import pytest
import torch
from flwr.app import ArrayRecord, MetricRecord, RecordDict

from fedmed.federation.communication import VolumeMeter, compress, decompress, payload_bytes
from fedmed.model import Net, count_parameters


def _overhead(record: ArrayRecord, num_parameters: int, bytes_per_value: int) -> int:
    return record.count_bytes() - num_parameters * bytes_per_value


def test_counted_bytes_match_the_parameter_size() -> None:
    model = Net()
    update = compress(model.state_dict(), "float32")
    overhead = _overhead(update, count_parameters(model), 4)
    # Only keys and NumPy headers on top of 4 bytes per parameter: well under 1% of the payload.
    assert 0 < overhead < 0.01 * update.count_bytes()


def test_float16_halves_the_array_data() -> None:
    model = Net()
    n = count_parameters(model)
    full, half = compress(model.state_dict(), "float32"), compress(model.state_dict(), "float16")
    assert full.count_bytes() - _overhead(full, n, 4) == 2 * (half.count_bytes() - _overhead(half, n, 2))
    assert _overhead(full, n, 4) == _overhead(half, n, 2)  # same keys and headers
    assert half.count_bytes() == pytest.approx(full.count_bytes() / 2, rel=0.01)


def test_float16_round_trip_keeps_shapes_within_float16_precision() -> None:
    state = Net().state_dict()
    restored = decompress(compress(state, "float16")).to_torch_state_dict()
    assert restored.keys() == state.keys()
    for key, original in state.items():
        assert restored[key].dtype == torch.float32
        assert restored[key].shape == original.shape
        np.testing.assert_allclose(restored[key].numpy(), original.numpy(), rtol=1e-3, atol=1e-4)


def test_float32_passes_through_decompress_unchanged() -> None:
    state = Net().state_dict()
    restored = decompress(compress(state, "float32")).to_torch_state_dict()
    for key, original in state.items():
        assert torch.equal(restored[key], original)


def test_payload_counts_arrays_and_metrics() -> None:
    arrays = compress(Net().state_dict(), "float32")
    metrics = MetricRecord({"hospital": 0, "num-examples": 100})
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    assert payload_bytes(content) == arrays.count_bytes() + metrics.count_bytes()


def test_a_rounds_volume_is_taken_once() -> None:
    meter = VolumeMeter()
    assert meter.take_last_round() is None  # before Round 1
    meter.incoming([])
    assert meter.take_last_round() is not None
    assert meter.take_last_round() is None
