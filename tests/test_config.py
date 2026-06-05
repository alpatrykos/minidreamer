from pathlib import Path

import pytest

from minidreamer.config import load_config


def test_load_config_extends_relative_base(tmp_path: Path):
    base = tmp_path / "base.yaml"
    child_dir = tmp_path / "child"
    child_dir.mkdir()
    child = child_dir / "override.yaml"

    base.write_text(
        """
project:
  name: base
model:
  use_decoder: true
  stoch_dim: 32
training:
  beta_recon: 1.0
""",
        encoding="utf-8",
    )
    child.write_text(
        """
extends: ../base.yaml
project:
  name: child
model:
  stoch_dim: 16
""",
        encoding="utf-8",
    )

    config = load_config(child)

    assert config["project"]["name"] == "child"
    assert config["model"]["use_decoder"] is True
    assert config["model"]["stoch_dim"] == 16
    assert config["training"]["beta_recon"] == 1.0


def test_load_config_rejects_inheritance_cycles(tmp_path: Path):
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("extends: second.yaml\nproject: {name: first}\n", encoding="utf-8")
    second.write_text("extends: first.yaml\nproject: {name: second}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cycle"):
        load_config(first)


def test_checked_in_ablation_configs_resolve_from_base():
    no_decoder = load_config("configs/ablations/fourrooms_no_decoder.yaml")
    horizon_12 = load_config("configs/ablations/fourrooms_horizon_12.yaml")
    restricted_actions = load_config("configs/ablations/fourrooms_restricted_actions.yaml")

    assert no_decoder["env"]["id"] == "MiniGrid-FourRooms-v0"
    assert no_decoder["model"]["use_decoder"] is False
    assert no_decoder["training"]["beta_recon"] == 0.0
    assert horizon_12["planner"]["horizon"] == 12
    assert horizon_12["model"]["stoch_dim"] == 32
    assert restricted_actions["env"]["action_space"] == "restricted_3"


def test_checked_in_curriculum_configs_resolve_from_base():
    empty = load_config("configs/curriculum/empty_8x8_world_model.yaml")
    empty_restricted = load_config("configs/curriculum/empty_8x8_restricted_actions.yaml")

    assert empty["env"]["id"] == "MiniGrid-Empty-8x8-v0"
    assert empty["env"]["action_space"] == "full"
    assert empty["planner"]["horizon"] == 8
    assert empty_restricted["env"]["id"] == "MiniGrid-Empty-8x8-v0"
    assert empty_restricted["env"]["action_space"] == "restricted_3"
