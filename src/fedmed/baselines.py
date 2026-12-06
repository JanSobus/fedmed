"""The two reference points every federated result is read against.

- Centralized baseline: one model trained on all Hospitals' training images pooled,
  i.e. what the Federation could reach if privacy did not matter (upper bound).
- Local-only baseline: each Hospital trains alone on its own images, i.e. what a
  Hospital gets without joining the Federation (lower bound).

Both reuse the Federation's data split, model, training loop and hyperparameters,
and train for as many epochs as the Federation's Hospitals do in total
(Rounds x local epochs), so the comparison is like for like.
"""

import torch

from fedmed import results
from fedmed.data import HospitalData, ImageSet, load
from fedmed.energy import measure
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.results import RunKind
from fedmed.training import evaluate, sgd, stream_seed, train_epoch

CENTRALIZED_STREAM = 99
"""Random stream of the Centralized baseline; Local-only uses the Hospital's id (0-98)."""


def _train(
    settings: RunSettings,
    train_images: ImageSet,
    hospitals: dict[int, HospitalData],
    kind: RunKind,
    hospital: int | None = None,
) -> results.RunResult:
    """Train one model and record Global accuracy and Hospital accuracy after every epoch."""
    torch.manual_seed(settings.seed)  # pyright: ignore[reportUnknownMemberType]
    model = Net()
    optimizer = sgd(model, settings.learning_rate, settings.momentum)
    global_test = load(settings.dataset, "test").eval_loader()
    hospital_tests = {h: d.test.eval_loader() for h, d in hospitals.items()}
    stream = CENTRALIZED_STREAM if hospital is None else hospital
    run = results.RunResult(config=settings.results_config(kind, hospital))

    def record(epoch: int) -> None:
        ev = evaluate(model, global_test)
        run.rounds.append(
            results.RoundRecord(
                round=epoch,
                global_accuracy=ev.accuracy,
                global_loss=ev.loss,
                class_accuracy={str(c): a for c, a in ev.class_accuracy.items()},
                hospital_accuracy={str(h): evaluate(model, t).accuracy for h, t in hospital_tests.items()},
            )
        )

    with measure() as measured:
        record(0)
        for epoch in range(1, settings.num_rounds * settings.local_epochs + 1):
            seed = stream_seed(settings.seed, epoch, stream)
            train_epoch(model, train_images.loader(settings.batch_size, shuffle=True, seed=seed), optimizer)
            record(epoch)
    run.energy = measured.energy
    return run


def _all_hospitals(settings: RunSettings) -> dict[int, HospitalData]:
    return {h: settings.hospital_data(h) for h in range(settings.num_hospitals)}


def centralized(settings: RunSettings) -> results.RunResult:
    """Pool every Hospital's training images (never their held-out test images) and train once."""
    hospitals = _all_hospitals(settings)
    pooled = ImageSet(
        torch.cat([d.train.images for d in hospitals.values()]),
        torch.cat([d.train.labels for d in hospitals.values()]),
    )
    return _train(settings, pooled, hospitals, "centralized")


def local_only(settings: RunSettings, hospital: int) -> results.RunResult:
    """One Hospital trains alone; Hospital accuracy is on its own held-out images."""
    data = settings.hospital_data(hospital)
    return _train(settings, data.train, {hospital: data}, "local-only", hospital)
