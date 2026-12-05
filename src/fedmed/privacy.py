"""Patient-level DP for one Hospital: noise calibration, DP-SGD and the Privacy accountant.

Each Hospital trains with DP-SGD (Opacus): per-image gradients are clipped to
MAX_GRAD_NORM and Gaussian noise is added. Before the first Round, the Hospital
fixes one noise multiplier so that *all* its planned local steps, over every Round,
spend exactly its target Privacy budget. Its Privacy accountant then carries the
spent budget from Round to Round; it must never restart at zero (see ADR 0001).
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
from opacus import PrivacyEngine  # pyright: ignore[reportMissingTypeStubs]
from opacus.accountants import RDPAccountant  # pyright: ignore[reportMissingTypeStubs]
from opacus.accountants.utils import (  # pyright: ignore[reportMissingTypeStubs]
    get_noise_multiplier,  # pyright: ignore[reportUnknownVariableType]
)
from torch import nn
from torch.utils.data import DataLoader

DELTA = 1e-5
"""Fixed delta of the (epsilon, delta) guarantee; well below 1 / (images per Hospital)."""

MAX_GRAD_NORM = 1.0
"""Per-image gradient clipping norm C, the same for every epsilon."""

RDP_ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(11, 64)) + [64, 80, 96, 128, 192, 256, 512]
"""Renyi-DP orders searched when converting to (epsilon, delta). Opacus's default stops at
63, which its own noise search hits as the optimum; extending it keeps the bound tight."""


@dataclass(frozen=True)
class PrivacyPlan:
    """The DP-SGD settings a Hospital fixes up front to spend exactly its Privacy budget."""

    target_epsilon: float
    noise_multiplier: float
    sample_rate: float
    total_steps: int


def plan(
    target_epsilon: float, num_examples: int, batch_size: int, num_rounds: int, local_epochs: int
) -> PrivacyPlan:
    """Calibrate the noise multiplier for every local step this Hospital will take.

    Matches Opacus's Poisson sampling: an epoch is ceil(N / B) steps, each including
    every image independently with probability 1 / ceil(N / B).
    """
    steps_per_epoch = math.ceil(num_examples / batch_size)
    sample_rate = 1 / steps_per_epoch
    total_steps = steps_per_epoch * local_epochs * num_rounds
    sigma = get_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=DELTA,
        sample_rate=sample_rate,
        steps=total_steps,
        accountant="rdp",
        alphas=RDP_ORDERS,
    )
    return PrivacyPlan(target_epsilon, float(sigma), sample_rate, total_steps)


def restore_accountant(plan: PrivacyPlan, steps_taken: int) -> RDPAccountant:
    """A Privacy accountant that already counts `steps_taken` DP-SGD steps under `plan`."""
    accountant = RDPAccountant()
    if steps_taken > 0:
        accountant.history = [(plan.noise_multiplier, plan.sample_rate, steps_taken)]
    return accountant


def _history(accountant: RDPAccountant) -> list[tuple[float, float, int]]:
    return cast(list[tuple[float, float, int]], accountant.history)


def steps_taken(accountant: RDPAccountant) -> int:
    """Total DP-SGD steps the accountant has recorded (what to persist between Rounds)."""
    return sum(steps for _, _, steps in _history(accountant))


def epsilon_spent(accountant: RDPAccountant) -> float:
    if not _history(accountant):
        return 0.0
    return float(accountant.get_epsilon(delta=DELTA, alphas=RDP_ORDERS))  # pyright: ignore[reportUnknownMemberType]


def make_private(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    plan: PrivacyPlan,
    accountant: RDPAccountant,
) -> tuple[nn.Module, torch.optim.Optimizer, DataLoader[tuple[torch.Tensor, ...]]]:
    """Wrap model, optimizer and loader for DP-SGD; every step is recorded in `accountant`.

    The returned module wraps `model` and shares its parameters, so read weights
    from `model` itself afterwards.
    """
    engine = PrivacyEngine(accountant="rdp")
    engine.accountant = accountant  # the optimizer's step hook reports to this accountant
    wrapped = engine.make_private(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=plan.noise_multiplier,
        max_grad_norm=MAX_GRAD_NORM,
        poisson_sampling=True,
    )
    return (
        cast(nn.Module, wrapped[0]),
        cast(torch.optim.Optimizer, wrapped[1]),
        cast(DataLoader[tuple[torch.Tensor, ...]], wrapped[2]),
    )
