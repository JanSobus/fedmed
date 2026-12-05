"""A Hospital: trains the shared model on its own images and sends back its Hospital update."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedmed.data import hospital_train_set
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import sgd, train_epoch

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    settings = RunSettings.from_context(context)
    hospital = int(context.node_config["partition-id"])
    server_round = msg.content.config_records["config"]["server-round"]
    assert isinstance(server_round, int)
    torch.set_num_threads(settings.threads_per_hospital)
    torch.manual_seed(settings.seed * 10_000 + server_round * 100 + hospital)  # pyright: ignore[reportUnknownMemberType]

    model = Net()
    model.load_state_dict(msg.content.array_records["arrays"].to_torch_state_dict())

    images = hospital_train_set(settings.dataset, hospital, settings.num_hospitals, settings.seed)
    loader = images.loader(settings.batch_size, shuffle=True, seed=settings.seed + server_round)
    optimizer = sgd(model, settings.learning_rate, settings.momentum)
    loss = 0.0
    for _ in range(settings.local_epochs):
        loss = train_epoch(model, loader, optimizer)

    metrics = MetricRecord({"train-loss": loss, "num-examples": len(images)})
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
    return Message(content=content, reply_to=msg)
