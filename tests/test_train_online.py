"""Online orchestration checks using synthetic checkpoints and tiny games only."""

import copy
import hashlib
import random

import numpy as np
import pytest
import torch

from scripts import train_online as runner
from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.training.checkpoint import save_training_checkpoint
from chess_rl.utils.replay_buffer import ReplayBuffer, Transition


def assert_equal(left, right):
    if isinstance(left, Transition):
        assert_equal(vars(left), vars(right))
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


@pytest.fixture
def parent(tmp_path):
    agent = StateActionDQNAgent(spatial=True, epsilon=0., lr=.003)
    # Populate Adam moments and make policy/target distinct to detect accidental sync.
    parameter = next(agent.policy_net.parameters())
    parameter.sum().backward()
    agent.optimizer.step()
    path = tmp_path / "parent.pt"
    save_training_checkpoint(str(path), agent, ReplayBuffer(1), dict(
        architecture="spatial", updates=5000,
        settings={"puzzles": "synthetic.csv", "eval_seeds": [54321, 98765]},
        data={"puzzle": {"heldout_records": 1}},
        selected_items=[{"kind": "puzzle", "identity": "fixture", "split": "heldout"}],
    ))
    return path


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_initialization_preserves_both_networks_but_resets_online_state(parent, device):
    saved = torch.load(parent, weights_only=False)
    agent, replay, metadata = runner.initialize(parent, device)
    for name in ("policy_net", "target_net"):
        actual = {k: v.cpu() for k, v in getattr(agent, name).state_dict().items()}
        assert_equal(actual, saved["agent"][name])
    assert saved["agent"]["optimizer"]["state"]
    assert not agent.optimizer.state
    assert isinstance(agent.optimizer, torch.optim.Adam)
    assert agent.optimizer.param_groups[0]["lr"] == .0001
    assert (agent.gamma, agent.epsilon, agent.epsilon_min, agent.epsilon_decay) == (
        .99, .30, .05, .998)
    assert len(replay) == 0 and replay.buffer.maxlen == 10000
    assert not replay.priorities
    assert_equal(metadata, saved["metadata"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_real_evaluation_preserves_training_state_and_rng(parent, monkeypatch, device):
    monkeypatch.setitem(runner.CONFIG, "eval_per_color", 1)
    monkeypatch.setitem(runner.CONFIG, "max_agent_steps", 2)
    agent, replay, _ = runner.initialize(parent, device)
    # Check populated Adam state too, not only an empty optimizer.
    parameter = next(agent.policy_net.parameters())
    parameter.sum().backward()
    agent.optimizer.step()
    state = torch.zeros(18, 8, 8)
    replay.push(state, 1, .2, state, True, [])
    before = copy.deepcopy((agent.state_dict(), replay.state_dict()))
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    monkeypatch.setattr(agent.optimizer, "step", lambda: pytest.fail("Evaluation optimized"))
    results = runner.evaluate_blocks(agent, 1000)
    assert [r["seed"] for r in results] == [54321, 98765]
    assert all(r["episodes"] == 2 and r["truncated"] == 2 for r in results)
    assert_equal(before, (agent.state_dict(), replay.state_dict()))
    assert agent.policy_net.training and not agent.target_net.training
    assert_equal(rng, (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def test_evaluation_restores_all_rng_even_on_failure(parent, monkeypatch):
    agent, _, _ = runner.initialize(parent, "cpu")
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

    def fail(*args):
        random.random()
        np.random.random()
        torch.rand(1)
        if torch.cuda.is_available():
            torch.rand(1, device="cuda")
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(runner, "evaluate", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        runner.evaluate_blocks(agent, 0)
    assert_equal(before, (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                         torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def test_synthetic_run_updates_saves_evaluates_and_preserves_parent(parent, tmp_path, monkeypatch):
    for key, value in dict(episodes=2, max_agent_steps=2, batch_size=2,
                           min_replay_size=3, checkpoint_every=1, progress_every=1,
                           evaluation_every=1, target_update_frequency=1,
                           eval_per_color=1).items():
        monkeypatch.setitem(runner.CONFIG, key, value)
    before = hashlib.sha256(parent.read_bytes()).hexdigest()
    output = tmp_path / "online"
    metadata = runner.run(parent, output, "cpu")
    first = torch.load(output / "episode_1.pt", weights_only=False)
    last = torch.load(output / "episode_2.pt", weights_only=False)
    assert metadata["episodes"] == 2 and metadata["online_updates"] == 2
    assert list(metadata["evaluations"]) == ["0", "1", "2"]
    assert not metadata["met_win_target"]
    assert metadata["parent_sha256"] == before
    assert metadata["selected_items"] == metadata["parent_metadata"]["selected_items"]
    assert metadata["parent_metadata"]["updates"] == 5000
    assert first["agent"]["epsilon"] == .30  # No decay before replay warm-up.
    assert last["agent"]["epsilon"] == pytest.approx(.30 * .998)
    assert last["agent"]["optimizer"]["state"]
    assert len(last["replay_buffer"]["transitions"]) == 4
    transitions = last["replay_buffer"]["transitions"]
    assert transitions[0].state[17].eq(1).all()  # White first episode.
    assert transitions[2].state[17].eq(0).all()  # Black second episode.
    for index in (1, 3):
        assert not transitions[index].done
        assert transitions[index].next_legal_actions
        assert transitions[index].reward == pytest.approx(-.1)
    assert_equal(last["agent"]["policy_net"], last["agent"]["target_net"])
    original = torch.load(parent, weights_only=False)["agent"]["policy_net"]
    assert any(not torch.equal(value, original[key])
               for key, value in last["agent"]["policy_net"].items())
    assert len((output / "progress.jsonl").read_text().splitlines()) == 2
    assert all((output / f"evaluation_{n}.json").is_file() for n in (0, 1, 2))
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == before


def test_existing_output_rejected_before_loading(parent, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "initialize", lambda *a: pytest.fail("Should not load"))
    with pytest.raises(SystemExit):
        runner.main(["--parent", str(parent), "--output-dir", str(tmp_path)])


def test_approved_schedule_and_settings_are_passed(parent, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "evaluate_blocks", lambda a, n: calls.append(n) or [
        dict(seed=s, wins=70, episodes=100) for s in (54321, 98765)])

    def train(**kwargs):
        assert {k: kwargs[k] for k in (
            "episodes", "max_agent_steps", "batch_size", "min_replay_size",
            "target_update_frequency", "alternate_colors", "bootstrap_truncation",
        )} == dict(episodes=2000, max_agent_steps=150, batch_size=32,
                   min_replay_size=1000, target_update_frequency=10,
                   alternate_colors=True, bootstrap_truncation=True)
        assert kwargs["checkpoint_frequency"] == 100
        assert kwargs["evaluation_frequency"] == 1000
        assert runner.CONFIG["progress_every"] == 25
        assert random.getstate() == random.Random(67890).getstate()
        for n in (1000, 2000):
            kwargs["evaluation_callback"](n, kwargs["agent"])

    monkeypatch.setattr(runner, "train_against_random", train)
    metadata = runner.run(parent, tmp_path / "online", "cpu")
    assert calls == [0, 1000, 2000]
    assert metadata["met_win_target"]
