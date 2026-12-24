"""Deterministic evaluation controls; synthetic checkpoints only."""

import copy
from dataclasses import asdict
import json
import random

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from scripts import evaluate_mate_override as experiment
from chess_rl.agents.random_agent import RandomAgent
from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.checkpoint import save_training_checkpoint
from chess_rl.training.train_dqn import (
    evaluate_against_random_both_colors, save_greedy_evaluation_game,
)
from chess_rl.utils.action_encoder import encode_move
from chess_rl.utils.replay_buffer import ReplayBuffer


def scholars_position():
    board = chess.Board()
    for move in "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6".split():
        board.push_uci(move)
    return board


SPECIAL_MATES = [
    ("7k/5P2/p4K2/5B2/8/8/8/5R2 w - - 0 2", "f7f8q"),
    ("7k/5P2/p4K2/5B2/8/8/8/5R2 w - - 0 2", "f7f8r"),
    ("4rkr1/4p1p1/p7/8/8/8/8/4K2R w K - 0 2", "e1g1"),
    # En passant opens the rook's fifth rank; king escapes are covered/blocked.
    ("8/8/5K1p/R2pP2k/8/5PB1/8/8 w - d6 0 2", "e5d6"),
]


@pytest.mark.parametrize("fen,uci", SPECIAL_MATES)
@pytest.mark.parametrize("mirror", [False, True])
def test_special_mates_preserve_order_and_complete_board_state(fen, uci, mirror):
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    if mirror:
        board = board.mirror()
        move = chess.Move(chess.square_mirror(move.from_square),
                          chess.square_mirror(move.to_square), promotion=move.promotion)
    assert board.is_valid()
    before = copy.deepcopy(board.__dict__)
    legal = list(board.legal_moves)
    mates = experiment.immediate_mates(board, legal)
    assert move in mates
    assert mates == [m for m in legal if m in mates]
    assert board.__dict__ == before
    for candidate in legal:
        other = board.copy()
        other.push(candidate)
        assert (candidate in mates) == other.is_checkmate()


def test_capture_mate_and_nonempty_history_preserved():
    board = scholars_position()
    before = board.copy(stack=True)
    mates = experiment.immediate_mates(board, list(board.legal_moves))
    assert chess.Move.from_uci("h5f7") in mates
    assert board.is_capture(chess.Move.from_uci("h5f7"))
    assert board.fen() == before.fen() and board.move_stack == before.move_stack
    while before.move_stack:
        assert board.pop() == before.pop()
        assert board.fen() == before.fen()


@pytest.mark.parametrize("fen,uci,kind", [
    ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "g6f7", "stalemate"),
    ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "g6h6", "check"),
])
def test_check_and_stalemate_are_not_mate(fen, uci, kind):
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    after = board.copy()
    after.push(move)
    assert after.is_stalemate() if kind == "stalemate" else after.is_check()
    assert not after.is_checkmate()
    assert move not in experiment.immediate_mates(board, list(board.legal_moves))


def test_first_mate_selected_even_if_neural_prefers_another_mate():
    board = chess.Board(SPECIAL_MATES[0][0])
    mates = experiment.immediate_mates(board, list(board.legal_moves))
    assert len(mates) > 1

    class FixedAgent:
        def select_action(self, state, legal_moves):
            return encode_move(mates[-1])

    chosen, neural, found = experiment.select_move(FixedAgent(), board, True)
    assert chosen == mates[0] and neural == mates[-1] and found == mates
    assert experiment.select_move(FixedAgent(), board, False)[0] == mates[-1]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_no_mate_action_and_rng_exactly_match_production(device):
    agent = StateActionDQNAgent(spatial=True, device=device, epsilon=0.)
    board = chess.Board()
    with experiment.evaluation_only(agent):
        rng = random.getstate()
        baseline = experiment.select_move(agent, board, False)
        after = random.getstate()
        random.setstate(rng)
        hybrid = experiment.select_move(agent, board, True)
        assert baseline == hybrid and baseline[2] == []
        assert random.getstate() == after
        random.setstate(rng)
        action = agent.select_action(experiment.encode_board(board), list(board.legal_moves))
        assert encode_move(baseline[0]) == action and random.getstate() == after


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_baseline_full_trajectory_and_rng_match_existing_loop(tmp_path, color):
    torch.manual_seed(7)
    agent = StateActionDQNAgent(spatial=True, epsilon=.37)
    with experiment.evaluation_only(agent):
        random.seed(123)
        row, actual = experiment.play_game(agent, color, False, max_decisions=20)
        rng = random.getstate()
        random.seed(123)
        env = ChessEnv()
        result = save_greedy_evaluation_game(env, agent, RandomAgent(),
                                             tmp_path / "reference.pgn", 20, color)
        assert list(actual.mainline_moves()) == env.board.move_stack
        assert row["final_fen"] == env.board.fen()
        assert row["agent_steps"] == result.agent_steps
        assert row["final_material"] == result.final_material_balance
        assert random.getstate() == rng


def test_balanced_blocks_reproduce_existing_summary_and_order(tmp_path):
    agent = StateActionDQNAgent(spatial=True, epsilon=.4)
    actual = experiment.evaluate_block(agent, 98, False, tmp_path / "new", 2, 5)
    with experiment.evaluation_only(agent):
        random.seed(98)
        expected = asdict(evaluate_against_random_both_colors(ChessEnv(), agent, RandomAgent(), 2, 5))
    assert not experiment.compare_historical(actual, expected)
    rows = [json.loads(line) for line in (tmp_path / "new/games.jsonl").read_text().splitlines()]
    assert [r["color"] for r in rows] == ["white", "white", "black", "black"]
    assert agent.epsilon == .4
    with pytest.raises(FileExistsError):
        experiment.evaluate_block(agent, 98, True, tmp_path / "new", 2, 5)


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_restores_rng_exploration_networks_optimizer_and_leaves_replay(tmp_path, fail):
    agent = StateActionDQNAgent(spatial=True, epsilon=.3)
    # Synthetic Adam state distinguishes preservation from accidental clearing.
    next(agent.policy_net.parameters()).sum().backward()
    agent.optimizer.step()
    replay = ReplayBuffer(3)
    tensor = torch.zeros(18, 8, 8)
    replay.push(tensor, 0, 0., tensor, True, [])
    replay_before = copy.deepcopy(replay.state_dict())
    before = copy.deepcopy(agent.state_dict())
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    try:
        with experiment.evaluation_only(agent):
            assert agent.epsilon == 0.
            assert not agent.policy_net.training and not agent.target_net.training
            random.random()
            np.random.random()
            torch.rand(1)
            if torch.cuda.is_available():
                torch.rand(1, device="cuda")
            if fail:
                raise RuntimeError("synthetic failure")
            experiment.play_game(agent, chess.WHITE, True, 2)
    except RuntimeError as error:
        assert fail and str(error) == "synthetic failure"
    experiment.assert_unchanged(before, agent.state_dict())
    assert agent.policy_net.training and agent.target_net.training
    assert random.getstate() == rng[0]
    np.testing.assert_equal(np.random.get_state(), rng[1])
    assert torch.equal(torch.get_rng_state(), rng[2])
    experiment.assert_unchanged(rng[3], torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    assert replay.state_dict()["priorities"] == replay_before["priorities"]
    assert len(replay) == 1 and replay.buffer[0].action == 0
    assert torch.equal(replay.buffer[0].state, replay_before["transitions"][0].state)


def test_optimizer_guard_is_not_a_production_monkeypatch():
    agent = StateActionDQNAgent(spatial=True)
    original = agent.optimizer.step
    with experiment.evaluation_only(agent), pytest.raises(AssertionError, match="forbidden"):
        agent.optimizer.step()
    assert agent.optimizer.step == original


def test_loading_preserves_distinct_weights_and_checkpoint_bytes(tmp_path):
    original = StateActionDQNAgent(spatial=True)
    with torch.no_grad():
        next(original.target_net.parameters()).add_(1)
    path = tmp_path / "synthetic.pt"
    save_training_checkpoint(str(path), original, ReplayBuffer(1), {"architecture": "spatial"})
    digest = experiment.sha256(path)
    with experiment.isolated_rng():
        loaded, _ = experiment.load_agent(path, "cpu")
    for name in ("policy_net", "target_net"):
        experiment.assert_unchanged(getattr(original, name).state_dict(), getattr(loaded, name).state_dict())
    experiment.evaluate_block(loaded, 5, True, tmp_path / "evaluation", 1, 2)
    assert experiment.sha256(path) == digest


def test_hybrid_converts_missed_mate_and_separates_counterfactual_metrics(monkeypatch):
    class ScholarEnv(ChessEnv):
        def reset(self):
            self.board = scholars_position()
            self.done = False
            return self.get_state()

    class MissAgent:
        def select_action(self, state, legal_moves):
            return encode_move(chess.Move.from_uci("h5h3"))

    monkeypatch.setattr(experiment, "ChessEnv", ScholarEnv)
    row, game = experiment.play_game(MissAgent(), chess.WHITE, True, 1)
    assert row["outcome"] == "win" and row["agent_steps"] == 1
    assert row["interventions"] == row["interventions_neural_missed"] == 1
    assert row["interventions_neural_already_mated"] == 0
    assert row["mates_selected"] == row["mate_opportunities"] == 1
    assert game.end().board().is_checkmate()


def test_historical_mismatch_is_not_silently_accepted():
    assert experiment.compare_historical({"games": 100, "wins": 9},
                                         {"episodes": 100, "wins": 10}) == {"wins": (10, 9)}


def test_paired_manifest_is_fixed_unique_balanced_and_rng_independent():
    before = random.getstate()
    manifest = experiment.paired_manifest()
    assert manifest == experiment.paired_manifest()
    assert random.getstate() == before
    assert len(manifest) == len({r["seed"] for r in manifest}) == 1000
    expected = random.Random(2026122304)
    assert [r["seed"] for r in manifest] == [expected.getrandbits(63) for _ in range(1000)]
    for block in range(1, 11):
        rows = [r for r in manifest if r["block"] == block]
        assert [r["color"] for r in rows] == ["white"] * 50 + ["black"] * 50


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_seeded_pair_repeats_despite_intervening_game_and_restores_all_rng(device):
    agent = StateActionDQNAgent(spatial=True, device=device)
    entry = dict(block=1, number=1, color="black", seed=109876543210)
    with experiment.evaluation_only(agent):
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                  torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        a, ga = experiment.play_seeded_game(agent, entry, False, 8)
        experiment.play_seeded_game(agent, dict(entry, seed=76), True, 3)
        b, gb = experiment.play_seeded_game(agent, entry, True, 8)
        again, gg = experiment.play_seeded_game(agent, entry, False, 8)
        assert a == again and str(ga) == str(gg)
        assert experiment.verify_pair(a, b, ga, gb)["verified"]
        assert random.getstate() == before[0]
        np.testing.assert_equal(np.random.get_state(), before[1])
        assert torch.equal(torch.get_rng_state(), before[2])
        experiment.assert_unchanged(before[3], torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def mate_pair(neural_already_mates=False):
    board = scholars_position()
    mates = experiment.immediate_mates(board, list(board.legal_moves))
    selected = mates[0] if neural_already_mates else chess.Move.from_uci("h5h3")
    event = dict(ply=6, fen=board.fen(), mates=[m.uci() for m in mates], neural=selected.uci())
    a, b = board.copy(), board.copy()
    a.push(selected)
    b.push(mates[0])
    common = dict(block=1, number=1, seed=4, color="white", initial_rng_sha256="same", opportunities=[event])
    neural = dict(common, final_fen=a.fen(), outcome="win" if neural_already_mates else "truncated")
    hybrid = dict(common, final_fen=b.fen(), outcome="win")
    return neural, hybrid, chess.pgn.Game.from_board(a), chess.pgn.Game.from_board(b)


@pytest.mark.parametrize("already_wins", [False, True])
def test_pair_verifies_first_mate_prefix_and_preserves_original_win(already_wins):
    result = experiment.verify_pair(*mate_pair(already_wins))
    assert result["verified"]
    assert result["first_mate_decision"] == 4
    assert result["converted"] == (not already_wins)
    assert result["first_difference_ply"] == (None if already_wins else 6)


@pytest.mark.parametrize("corruption", ["seed", "rng", "prefix", "no_mate", "not_win", "missed_mate"])
def test_pair_rejects_unexpected_divergences(corruption):
    a, b, ga, gb = mate_pair()
    if corruption == "seed": b["seed"] += 1
    elif corruption == "rng": b["initial_rng_sha256"] = "different"
    elif corruption == "prefix":
        board = chess.Board()
        board.push_uci("d2d4")
        gb = chess.pgn.Game.from_board(board)
        b["final_fen"] = board.fen()
    elif corruption == "no_mate": a["opportunities"] = []
    elif corruption == "not_win": b["outcome"] = "draw"
    elif corruption == "missed_mate":
        gb = ga
        b["final_fen"] = a["final_fen"]
    with pytest.raises(AssertionError):
        experiment.verify_pair(a, b, ga, gb)


def test_failure_reversal_denominator_includes_first_decision():
    board = chess.Board()
    for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
        board.push_uci(uci)
    result = experiment.failure_features(chess.pgn.Game.from_board(board), chess.WHITE)
    assert result["immediate_reversals"] == 2
    assert result["reversal_fraction"] == pytest.approx(2/3)
    assert result["reversal_at_least_30_percent"]
    assert not result["opponent_bare_king"]


@pytest.mark.parametrize("fen,color,bare,heavy", [
    ("7k/8/8/8/8/8/8/R3K3 w - - 0 1", chess.WHITE, True, True),
    ("7k/8/8/8/8/8/8/B3K3 w - - 0 1", chess.WHITE, True, False),
    ("7k/7p/8/8/8/8/8/R3K3 w - - 0 1", chess.WHITE, False, False),
    ("r3k3/8/8/8/8/8/8/7K b - - 0 1", chess.BLACK, True, True),
])
def test_failure_final_material_classification(fen, color, bare, heavy):
    result = experiment.failure_features(chess.pgn.Game.from_board(chess.Board(fen)), color)
    assert result["opponent_bare_king"] == bare
    assert result["bare_king_with_learner_rook_or_queen"] == heavy


def test_failure_summary_excludes_wins_and_counts_overlapping_thresholds():
    rows = [dict(outcome=outcome, reason=reason, final_material=value, opponent_bare_king=True,
                 bare_king_with_learner_rook_or_queen=True, reversal_at_least_30_percent=False)
            for outcome, reason, value in [("draw", "STALEMATE", 5), ("truncated", "HORIZON", 9),
                                           ("loss", "CHECKMATE", 15), ("win", "CHECKMATE", 50)]]
    result = experiment.summarize_failures(rows)
    assert result["games"] == 3 and result["median_final_material"] == 9
    assert [result[f"material_at_least_{n}"] for n in (5, 9, 15)] == [3, 2, 1]
    assert result["stalemates"] == result["truncations"] == result["defeats"] == 1


def test_wilson_interval_known_value_and_boundaries():
    low, high = experiment.wilson_interval(70, 100)
    assert low == pytest.approx(.604151454, abs=1e-8)
    assert high == pytest.approx(.781051148, abs=1e-8)
    assert experiment.wilson_interval(0, 100)[0] == pytest.approx(0.)
    assert experiment.wilson_interval(100, 100)[1] == pytest.approx(1.)


def test_paired_cli_routes_without_historical_evaluation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "run_paired", lambda output, device: calls.append((output, device)))
    experiment.main(["--paired", "--device", "cpu", "--output", str(tmp_path)])
    assert calls == [(tmp_path, "cpu")]


def test_random_control_uses_unmodified_agent_and_separate_learner_rng():
    control = experiment.RuleControl()
    control.rng.seed("fixture")
    legal = list(chess.Board().legal_moves)
    expected = random.Random("fixture")
    random.seed(123)
    opponent = random.Random(123)
    for _ in range(20):
        assert control.choose(chess.Board(), legal) == expected.choice(legal)
        opponent.random()  # Exactly the existing neural selector's discarded draw.
        assert random.getstate() == opponent.getstate()


@pytest.mark.parametrize("fen,allowed", [
    ("7k/8/8/8/8/2p1q3/3P4/K7 w - - 0 1", {"d2e3"}),
    ("7k/8/8/8/8/2p1p3/3P4/K7 w - - 0 1", {"d2c3", "d2e3"}),
    ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", {"e5d6"}),
])
def test_capture_control_highest_victim_ties_and_en_passant(fen, allowed):
    board = chess.Board(fen)
    assert board.is_valid()
    control = experiment.RuleControl(capture=True)
    legal = list(board.legal_moves)
    expected = random.Random(0)
    candidates = [m for m in legal if m.uci() in allowed]
    for _ in range(30):
        assert control.choose(board, legal) == expected.choice(candidates)


def test_capture_control_no_capture_is_uniform_and_mate_still_overrides():
    board = chess.Board()
    control = experiment.RuleControl(capture=True)
    expected = random.Random(0)
    assert control.choose(board, list(board.legal_moves)) == expected.choice(list(board.legal_moves))
    board = scholars_position()
    chosen, _, mates = experiment.select_move(control, board, True)
    assert chosen == mates[0]


def test_random_control_pair_and_intervening_game_rng_isolation():
    control = experiment.RuleControl()
    entry = dict(block=1, number=1, color="white", seed=9832)
    a, ga = experiment.play_seeded_game(control, entry, False, 30)
    experiment.play_seeded_game(control, dict(entry, seed=111), True, 2)
    b, gb = experiment.play_seeded_game(control, entry, True, 30)
    assert experiment.verify_pair(a, b, ga, gb)["verified"]
    a2, ga2 = experiment.play_seeded_game(control, entry, False, 30)
    assert a == a2 and str(ga) == str(ga2)


def test_control_cli_does_not_run_paired_or_historical(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "run_controls", lambda out, source, device: calls.append((out, source, device)))
    experiment.main(["--controls", str(tmp_path / "old"), "--output", str(tmp_path / "new"), "--device", "cpu"])
    assert calls == [(tmp_path / "new", tmp_path / "old", "cpu")]
    with pytest.raises(SystemExit):
        experiment.main(["--controls", str(tmp_path), "--paired"])


def test_paired_win_difference_reports_discordant_pairs():
    a = [dict(block=1, number=i, color="white", seed=i, outcome=o)
         for i, o in enumerate(("win", "loss", "draw", "win"))]
    b = [dict(r, outcome=o) for r, o in zip(a, ("win", "win", "win", "loss"))]
    assert experiment.paired_win_difference(a, b) == dict(pairs=4, gained_wins=2, lost_wins=1, difference_percentage_points=25.)
