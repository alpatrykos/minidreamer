import torch
import pytest

from minidreamer.planning.cem import DiscreteCEMPlanner
from minidreamer.planning.evaluate_planner import PlannerEpisode, summarize_planner_results


class DummyWorldModel:
    def __init__(self):
        self.device = torch.device("cpu")

    def score_action_sequences(self, state, action_sequences, discount=0.99, use_done_mask=True):
        target = torch.tensor([1, 2, 0, 1], device=action_sequences.device)
        scores = -(action_sequences != target).float().sum(dim=-1)
        return {"scores": scores}


class DiagnosticWorldModel:
    def __init__(self):
        self.device = torch.device("cpu")

    def score_action_sequences(self, state, action_sequences, discount=0.99, use_done_mask=True):
        reward_pred = action_sequences.float()
        return {
            "scores": reward_pred.sum(dim=-1),
            "reward_pred": reward_pred,
            "done_prob": torch.full_like(reward_pred, 0.25),
        }


def test_discrete_cem_planner_finds_high_scoring_sequence():
    torch.manual_seed(0)
    planner = DiscreteCEMPlanner(
        world_model=DummyWorldModel(),
        action_dim=3,
        horizon=4,
        candidates=512,
        elites=64,
        iterations=5,
        discount=1.0,
        use_done_mask=False,
    )
    output = planner.plan(state=object())
    assert output.action == 1
    assert output.sequence == [1, 2, 0, 1]
    assert output.predicted_rewards == []
    assert output.predicted_done_probs == []


def test_discrete_cem_planner_reports_selected_rollout_diagnostics():
    torch.manual_seed(0)
    planner = DiscreteCEMPlanner(
        world_model=DiagnosticWorldModel(),
        action_dim=2,
        horizon=3,
        candidates=128,
        elites=16,
        iterations=3,
        discount=1.0,
        use_done_mask=False,
    )

    output = planner.plan(state=object())

    assert output.action == 1
    assert output.predicted_rewards == [1.0, 1.0, 1.0]
    assert output.predicted_done_probs == [0.25, 0.25, 0.25]


def test_summarize_planner_results_includes_diagnostics():
    results = [
        PlannerEpisode(
            success=True,
            total_return=1.0,
            length=2,
            terminated=True,
            truncated=False,
            planner_entropy=0.5,
            actions=[1, 2],
            plan_scores=[0.2, 0.4],
            predicted_first_rewards=[0.1, 0.2],
            predicted_first_done_probs=[0.3, 0.4],
        ),
        PlannerEpisode(
            success=False,
            total_return=0.0,
            length=1,
            terminated=False,
            truncated=True,
            planner_entropy=0.7,
            actions=[2],
            plan_scores=[0.6],
            predicted_first_rewards=[0.3],
            predicted_first_done_probs=[0.5],
        ),
    ]

    metrics = summarize_planner_results(results, action_dim=3)

    assert metrics["success_rate"] == 0.5
    assert metrics["terminated_rate"] == 0.5
    assert metrics["truncated_rate"] == 0.5
    assert metrics["planner_score_mean"] == pytest.approx(0.4)
    assert metrics["predicted_first_reward_mean"] == pytest.approx(0.2)
    assert metrics["predicted_first_done_prob_mean"] == pytest.approx(0.4)
    assert metrics["action_frequency_0"] == 0.0
    assert metrics["action_frequency_1"] == pytest.approx(1 / 3)
    assert metrics["action_frequency_2"] == pytest.approx(2 / 3)
