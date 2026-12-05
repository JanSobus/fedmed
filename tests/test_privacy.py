import pytest
import torch

from fedmed import privacy
from fedmed.data import load
from fedmed.model import Net
from fedmed.training import sgd, train_epoch


@pytest.mark.parametrize("target", [1.0, 2.0, 4.0, 8.0])
def test_calibrated_noise_spends_exactly_the_target_epsilon(target: float) -> None:
    plan = privacy.plan(target, num_examples=1100, batch_size=64, num_rounds=20, local_epochs=1)
    accountant = privacy.restore_accountant(plan, plan.total_steps)
    spent = privacy.epsilon_spent(accountant)
    assert target - 0.05 <= spent <= target


def test_smaller_hospitals_need_more_noise_for_the_same_epsilon() -> None:
    small = privacy.plan(4.0, num_examples=1100, batch_size=64, num_rounds=20, local_epochs=1)
    large = privacy.plan(4.0, num_examples=5000, batch_size=64, num_rounds=20, local_epochs=1)
    assert small.noise_multiplier > large.noise_multiplier


def _private_round(plan: privacy.PrivacyPlan, steps_before: int) -> int:
    """One Round of DP-SGD on synthetic data, starting from a persisted step count."""
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]
    model = Net()
    accountant = privacy.restore_accountant(plan, steps_before)
    private_model, optimizer, loader = privacy.make_private(
        model, sgd(model, 0.05, 0.9), load("synthetic", "train").loader(64, shuffle=True), plan, accountant
    )
    train_epoch(private_model, loader, optimizer)
    return privacy.steps_taken(accountant)


def test_accountant_keeps_spent_budget_across_rounds() -> None:
    plan = privacy.plan(4.0, num_examples=256, batch_size=64, num_rounds=3, local_epochs=1)
    steps = 0
    spent: list[float] = []
    for _ in range(3):
        steps = _private_round(plan, steps)
        spent.append(privacy.epsilon_spent(privacy.restore_accountant(plan, steps)))
    assert steps == plan.total_steps  # every step was recorded, none lost between Rounds
    assert spent[0] < spent[1] < spent[2]  # the budget accumulates instead of resetting
    assert spent[2] <= 4.0
