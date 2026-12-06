"""Communication volume and Update compression.

The Server's strategy counts the payload bytes of every training message: the
Downlink (shared model plus config, Server -> Hospital) and the Uplink (Hospital
update plus metrics, Hospital -> Server), per Hospital and per Round. Sizes come
from Flower's own record byte counts, i.e. the serialised array data plus keys;
transport framing (gRPC, TLS) is not included. Federated evaluation messages are a
measurement aid of this demo, not part of training, so they are not counted.

Update compression: a Hospital may send its update as float16, halving the Uplink.
The Server restores float32 before averaging, so the shared model and the Downlink
stay float32.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import override

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy

from fedmed.federation import records
from fedmed.results import Precision


def payload_bytes(content: RecordDict) -> int:
    """Bytes of every record in a message's content (arrays, metrics, config)."""
    return sum(record.count_bytes() for record in content.values())


def compress(state_dict: dict[str, torch.Tensor], precision: Precision) -> ArrayRecord:
    """The Hospital update as it goes on the Uplink, at the given numeric precision."""
    if precision == "float32":
        return ArrayRecord(state_dict)
    return ArrayRecord({k: v.half() if v.is_floating_point() else v for k, v in state_dict.items()})


def decompress(arrays: ArrayRecord) -> ArrayRecord:
    """Restore float32 for every float16 array (other arrays pass through unchanged)."""
    restored: dict[str, Array] = {}
    for key, array in arrays.items():
        values = array.numpy()
        restored[key] = Array(values.astype(np.float32)) if values.dtype == np.float16 else array
    return ArrayRecord(restored)


@dataclass
class RoundVolume:
    """Training payload bytes of one Round, keyed by Hospital id."""

    downlink: dict[str, int] = field(default_factory=lambda: {})
    uplink: dict[str, int] = field(default_factory=lambda: {})


class VolumeMeter:
    """Counts one strategy's Communication volume and restores float32 updates before averaging."""

    def __init__(self) -> None:
        self._last_round: RoundVolume | None = None
        self._downlink_by_node: dict[int, int] = {}

    def outgoing(self, messages: Iterable[Message]) -> list[Message]:
        sent = list(messages)
        self._downlink_by_node = {m.metadata.dst_node_id: payload_bytes(m.content) for m in sent}
        return sent

    def incoming(self, replies: Iterable[Message]) -> list[Message]:
        volume = RoundVolume()
        restored: list[Message] = []
        for reply in replies:
            if reply.has_content():
                hospital = str(records.integer(reply.content.metric_records["metrics"], "hospital"))
                volume.uplink[hospital] = payload_bytes(reply.content)
                volume.downlink[hospital] = self._downlink_by_node.get(reply.metadata.src_node_id, 0)
                reply.content["arrays"] = decompress(reply.content.array_records["arrays"])
            restored.append(reply)
        self._last_round = RoundVolume(
            dict(sorted(volume.downlink.items())), dict(sorted(volume.uplink.items()))
        )
        return restored

    def take_last_round(self) -> RoundVolume | None:
        """This Round's training Communication volume, once: None before Round 1 or if already taken."""
        volume, self._last_round = self._last_round, None
        return volume


class Metered(Strategy):
    """Wraps a strategy so its training messages pass through a VolumeMeter.

    Every decision (which Hospitals train, how updates are averaged, evaluation) stays
    with the wrapped strategy; this class only measures and decompresses on the way.
    """

    def __init__(self, inner: Strategy) -> None:
        self.inner: Strategy = inner
        self.meter: VolumeMeter = VolumeMeter()

    @override
    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        return self.meter.outgoing(self.inner.configure_train(server_round, arrays, config, grid))

    @override
    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        return self.inner.aggregate_train(server_round, self.meter.incoming(replies))

    @override
    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        return self.inner.configure_evaluate(server_round, arrays, config, grid)

    @override
    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]) -> MetricRecord | None:
        return self.inner.aggregate_evaluate(server_round, replies)

    @override
    def summary(self) -> None:
        self.inner.summary()
