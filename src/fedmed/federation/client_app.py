"""A Hospital: trains the shared model on its own images and sends back its Hospital update."""

from dataclasses import dataclass

import torch
from flwr.app import ConfigRecord, Context, Message, MetricRecord, MetricRecordValues, RecordDict
from flwr.clientapp import ClientApp

from fedmed import privacy
from fedmed.data import HospitalData
from fedmed.federation import records
from fedmed.federation.communication import compress
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import evaluate as evaluate_model
from fedmed.training import sgd, stream_seed, train_epoch

app = ClientApp()

ACCOUNTANT_STATE = "privacy-accountant"
"""Key in the Hospital's persistent Flower state holding its Privacy accountant's step count."""


@dataclass(frozen=True)
class _Hospital:
    """This Hospital, for one message: the run's settings, its id, the shared model and its data."""

    settings: RunSettings
    id: int
    model: Net
    data: HospitalData


def _receive(msg: Message, context: Context) -> _Hospital:
    settings = RunSettings.from_context(context)
    hospital = int(context.node_config["partition-id"])
    torch.set_num_threads(settings.threads_per_hospital)
    model = Net()
    model.load_state_dict(msg.content.array_records["arrays"].to_torch_state_dict())
    return _Hospital(settings, hospital, model, settings.hospital_data(hospital))


def _steps_so_far(context: Context) -> int:
    record = context.state.config_records.get(ACCOUNTANT_STATE)
    return 0 if record is None else records.integer(record, "steps")


@app.train()
def train(msg: Message, context: Context) -> Message:
    h = _receive(msg, context)
    settings, model, data = h.settings, h.model, h.data
    config = msg.content.config_records["config"]
    server_round = records.integer(config, "server-round")
    # One seed per (training seed, Round, Hospital) drives both batch order and DP noise.
    seed = stream_seed(settings.seed, server_round, h.id)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]

    loader = data.train.loader(settings.batch_size, shuffle=True, seed=seed)
    optimizer: torch.optim.Optimizer = sgd(model, settings.learning_rate, settings.momentum)
    trained: torch.nn.Module = model
    metrics: dict[str, MetricRecordValues] = {"hospital": h.id, "num-examples": len(data.train)}

    accountant = None
    if settings.dp_enabled:
        plan = settings.privacy_plan(len(data.train))
        accountant = privacy.restore_accountant(plan, _steps_so_far(context))
        trained, optimizer, loader = privacy.make_private(model, optimizer, loader, plan, accountant)
        metrics["noise-multiplier"] = plan.noise_multiplier

    # FedProx: the Server sends mu; the Hospital anchors to the shared model it received.
    proximal_mu = 0.0
    anchor: list[torch.Tensor] | None = None
    if settings.strategy == "fedprox":
        proximal_mu = records.number(config, "proximal-mu")
        anchor = [p.detach().clone() for p in model.parameters()]

    loss = 0.0
    for _ in range(settings.local_epochs):
        loss = train_epoch(trained, loader, optimizer, proximal_mu=proximal_mu, anchor=anchor)
    metrics["train-loss"] = loss

    if accountant is not None:
        context.state[ACCOUNTANT_STATE] = ConfigRecord({"steps": privacy.steps_taken(accountant)})
        metrics["budget-spent"] = privacy.epsilon_spent(accountant)

    # `model` shares its parameters with the DP wrapper, so its state_dict has the trained weights.
    update = compress(model.state_dict(), settings.precision)
    content = RecordDict({"arrays": update, "metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Hospital accuracy: the shared model on this Hospital's own held-out images."""
    h = _receive(msg, context)
    ev = evaluate_model(h.model, h.data.test.eval_loader())
    metrics = MetricRecord(
        {"hospital": h.id, "accuracy": ev.accuracy, "loss": ev.loss, "num-examples": ev.num_examples}
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
