"""A Hospital: trains the shared model on its own images and sends back its Hospital update."""

import torch
from flwr.app import ConfigRecord, Context, Message, MetricRecord, MetricRecordValues, RecordDict
from flwr.clientapp import ClientApp

from fedmed import privacy
from fedmed.data import HospitalData, hospital_data
from fedmed.federation.communication import compress
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import evaluate as evaluate_model
from fedmed.training import sgd, train_epoch

app = ClientApp()

ACCOUNTANT_STATE = "privacy-accountant"
"""Key in the Hospital's persistent Flower state holding its Privacy accountant's step count."""


def _setup(msg: Message, context: Context) -> tuple[RunSettings, int, Net, HospitalData]:
    settings = RunSettings.from_context(context)
    hospital = int(context.node_config["partition-id"])
    torch.set_num_threads(settings.threads_per_hospital)
    model = Net()
    model.load_state_dict(msg.content.array_records["arrays"].to_torch_state_dict())
    data = hospital_data(
        settings.dataset, hospital, settings.num_hospitals, settings.split_seed, settings.split_alpha
    )
    return settings, hospital, model, data


def _steps_so_far(context: Context) -> int:
    record = context.state.config_records.get(ACCOUNTANT_STATE)
    if record is None:
        return 0
    steps = record["steps"]
    assert isinstance(steps, int)
    return steps


@app.train()
def train(msg: Message, context: Context) -> Message:
    settings, hospital, model, data = _setup(msg, context)
    server_round = msg.content.config_records["config"]["server-round"]
    assert isinstance(server_round, int)
    torch.manual_seed(settings.seed * 10_000 + server_round * 100 + hospital)  # pyright: ignore[reportUnknownMemberType]

    loader = data.train.loader(settings.batch_size, shuffle=True, seed=settings.seed + server_round)
    optimizer: torch.optim.Optimizer = sgd(model, settings.learning_rate, settings.momentum)
    trained: torch.nn.Module = model
    metrics: dict[str, MetricRecordValues] = {"hospital": hospital, "num-examples": len(data.train)}

    accountant = None
    if settings.dp_enabled:
        plan = privacy.plan(
            settings.epsilon, len(data.train), settings.batch_size, settings.num_rounds, settings.local_epochs
        )
        accountant = privacy.restore_accountant(plan, _steps_so_far(context))
        trained, optimizer, loader = privacy.make_private(model, optimizer, loader, plan, accountant)
        metrics["noise-multiplier"] = plan.noise_multiplier

    # FedProx: the Server sends mu; the Hospital anchors to the shared model it received.
    proximal_mu = 0.0
    anchor: list[torch.Tensor] | None = None
    if settings.strategy == "fedprox":
        mu = msg.content.config_records["config"]["proximal-mu"]
        assert isinstance(mu, float)
        proximal_mu = mu
        anchor = [p.detach().clone() for p in model.parameters()]

    loss = 0.0
    for _ in range(settings.local_epochs):
        loss = train_epoch(trained, loader, optimizer, proximal_mu=proximal_mu, anchor=anchor)
    metrics["train-loss"] = loss

    if accountant is not None:
        context.state[ACCOUNTANT_STATE] = ConfigRecord({"steps": privacy.steps_taken(accountant)})
        metrics["epsilon"] = privacy.epsilon_spent(accountant)

    # `model` shares its parameters with the DP wrapper, so its state_dict has the trained weights.
    update = compress(model.state_dict(), settings.precision)
    content = RecordDict({"arrays": update, "metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Hospital accuracy: the shared model on this Hospital's own held-out images."""
    _, hospital, model, data = _setup(msg, context)
    ev = evaluate_model(model, data.test.loader(512, shuffle=False))
    metrics = MetricRecord(
        {"hospital": hospital, "accuracy": ev.accuracy, "loss": ev.loss, "num-examples": ev.num_examples}
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
