"""A Hospital: trains the shared model on its own images and sends back its Hospital update."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedmed.data import HospitalData, hospital_data
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import evaluate as evaluate_model
from fedmed.training import sgd, train_epoch

app = ClientApp()


def _setup(msg: Message, context: Context) -> tuple[RunSettings, int, Net, HospitalData]:
    settings = RunSettings.from_context(context)
    hospital = int(context.node_config["partition-id"])
    torch.set_num_threads(settings.threads_per_hospital)
    model = Net()
    model.load_state_dict(msg.content.array_records["arrays"].to_torch_state_dict())
    data = hospital_data(
        settings.dataset, hospital, settings.num_hospitals, settings.seed, settings.split_alpha
    )
    return settings, hospital, model, data


@app.train()
def train(msg: Message, context: Context) -> Message:
    settings, hospital, model, data = _setup(msg, context)
    server_round = msg.content.config_records["config"]["server-round"]
    assert isinstance(server_round, int)
    torch.manual_seed(settings.seed * 10_000 + server_round * 100 + hospital)  # pyright: ignore[reportUnknownMemberType]

    loader = data.train.loader(settings.batch_size, shuffle=True, seed=settings.seed + server_round)
    optimizer = sgd(model, settings.learning_rate, settings.momentum)
    loss = 0.0
    for _ in range(settings.local_epochs):
        loss = train_epoch(model, loader, optimizer)

    metrics = MetricRecord({"train-loss": loss, "num-examples": len(data.train)})
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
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
