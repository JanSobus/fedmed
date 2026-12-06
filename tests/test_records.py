import pytest
from flwr.app import ConfigRecord, MetricRecord

from fedmed.federation import records


def test_reads_typed_values_from_flower_records() -> None:
    metrics = MetricRecord({"hospital": 2, "accuracy": 0.9, "num-examples": 100})
    assert records.integer(metrics, "hospital") == 2
    assert records.number(metrics, "accuracy") == 0.9
    assert records.number(metrics, "num-examples") == 100.0
    assert records.integer(ConfigRecord({"steps": 7}), "steps") == 7


def test_wrong_types_fail_loudly() -> None:
    config = ConfigRecord({"server-round": "3", "flag": True})
    with pytest.raises(TypeError, match="server-round"):
        records.integer(config, "server-round")
    with pytest.raises(TypeError, match="flag"):
        records.number(config, "flag")
