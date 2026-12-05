"""The two reference points every federated result is read against.

- Centralized baseline: one model trained on all Hospitals' training images pooled,
  i.e. what the Federation could reach if privacy did not matter (upper bound).
- Local-only baseline: each Hospital trains alone on its own images, i.e. what a
  Hospital gets without joining the Federation (lower bound).

Both reuse the Federation's data split, model, training loop and hyperparameters,
and train for as many epochs as the Federation's Hospitals do in total
(Rounds x local epochs), so the comparison is like for like.
"""

from typing import Literal

import torch

from fedmed import results
from fedmed.data import HospitalData, ImageSet, hospital_data, load
from fedmed.energy import measure
from fedmed.federation.settings import RunSettings
from fedmed.model import Net
from fedmed.training import evaluate, sgd, train_epoch

type BaselineKind = Literal["centralized", "local-only"]


def _config(
    settings: RunSettings, kind: BaselineKind, hospital: int | None
) -> dict[str, results.ConfigValue]:
    config: dict[str, results.ConfigValue] = {
        "kind": kind,
        "dataset": settings.dataset,
        "split": settings.split,
        "alpha": settings.alpha,
        "split-seed": settings.split_seed,
        "seed": settings.seed,
        "num-hospitals": settings.num_hospitals,
        "epochs": settings.num_rounds * settings.local_epochs,
        "batch-size": settings.batch_size,
        "learning-rate": settings.learning_rate,
        "momentum": settings.momentum,
    }
    if hospital is not None:
        config["hospital"] = hospital
    return config


def _train(
    settings: RunSettings,
    train_images: ImageSet,
    hospitals: dict[int, HospitalData],
    config: dict[str, results.ConfigValue],
) -> results.RunResult:
    """Train one model and record Global accuracy and Hospital accuracy after every epoch."""
    torch.manual_seed(settings.seed)  # pyright: ignore[reportUnknownMemberType]
    model = Net()
    optimizer = sgd(model, settings.learning_rate, settings.momentum)
    global_test = load(settings.dataset, "test").loader(512, shuffle=False)
    hospital_tests = {h: d.test.loader(512, shuffle=False) for h, d in hospitals.items()}
    run = results.RunResult(config=config)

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
            loader = train_images.loader(settings.batch_size, shuffle=True, seed=settings.seed + epoch)
            train_epoch(model, loader, optimizer)
            record(epoch)
    run.energy = measured.energy
    return run


def _all_hospitals(settings: RunSettings) -> dict[int, HospitalData]:
    return {
        h: hospital_data(
            settings.dataset, h, settings.num_hospitals, settings.split_seed, settings.split_alpha
        )
        for h in range(settings.num_hospitals)
    }


def centralized_config(settings: RunSettings) -> dict[str, results.ConfigValue]:
    return _config(settings, "centralized", None)


def local_only_config(settings: RunSettings, hospital: int) -> dict[str, results.ConfigValue]:
    return _config(settings, "local-only", hospital)


def centralized(settings: RunSettings) -> results.RunResult:
    """Pool every Hospital's training images (never their held-out test images) and train once."""
    hospitals = _all_hospitals(settings)
    pooled = ImageSet(
        torch.cat([d.train.images for d in hospitals.values()]),
        torch.cat([d.train.labels for d in hospitals.values()]),
    )
    return _train(settings, pooled, hospitals, centralized_config(settings))


def local_only(settings: RunSettings, hospital: int) -> results.RunResult:
    """One Hospital trains alone; Hospital accuracy is on its own held-out images."""
    data = _all_hospitals(settings)[hospital]
    return _train(settings, data.train, {hospital: data}, local_only_config(settings, hospital))
