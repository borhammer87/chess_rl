"""Evaluation-only immediate-mate intervention; never trains or restores replay.

Historical RNG: seed once per block, 50 White then 50 Black games. Always call
the production epsilon-zero selector, including on override decisions, both to
measure its counterfactual and to retain its random.random() consumption.
Shorter hybrid games still change subsequent RNG consumption: games are NOT paired.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import traceback

import chess
import chess.pgn
import numpy as np
import torch

from chess_rl.agents.random_agent import RandomAgent
from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.episodes import PIECE_VALUES, material_balance, total_material
from chess_rl.utils.action_encoder import decode_legal_action
from chess_rl.utils.board_encoder import encode_board


CHECKPOINTS = {
    "attempt_1": Path("checkpoints/demonstrations/attempt_1.pt"),
    "attempt_2": Path("checkpoints/demonstrations/attempt_2.pt"),
    "attempt_3": Path("checkpoints/online/attempt_3/episode_2000.pt"),
}
SEEDS = (54321, 98765)
PAIRED_MASTER_SEED = 2026122304


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def isolated_rng():
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3]:
            torch.cuda.set_rng_state_all(states[3])


def assert_unchanged(before, after):
    if isinstance(before, torch.Tensor):
        assert torch.equal(before, after)
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_unchanged(before[key], after[key])
    elif isinstance(before, (tuple, list)):
        assert len(before) == len(after)
        for a, b in zip(before, after):
            assert_unchanged(a, b)
    else:
        assert before == after


@contextmanager
def evaluation_only(agent):
    """Restore exploration, modes and all RNGs; verify networks and Adam state."""
    before = copy.deepcopy(agent.state_dict())
    modes = (agent.policy_net.training, agent.target_net.training)

    def forbid_update(*args, **kwargs):
        raise AssertionError("Optimization is forbidden in this evaluation")

    hook = agent.optimizer.register_step_pre_hook(forbid_update)
    try:
        with isolated_rng():
            agent.epsilon = 0.
            agent.policy_net.eval()
            agent.target_net.eval()
            yield
    finally:
        hook.remove()
        agent.epsilon = before["epsilon"]
        agent.policy_net.train(modes[0])
        agent.target_net.train(modes[1])
        assert_unchanged(before, agent.state_dict())


def immediate_mates(board, legal_moves):
    """One ply of exact terminal detection, in supplied original legal order."""
    mates = []
    for move in legal_moves:
        board.push(move)
        try:
            if board.is_checkmate():
                mates.append(move)
        finally:
            board.pop()
    return mates


def select_move(agent, board, hybrid):
    legal = list(board.legal_moves)
    neural = (agent.choose(board, legal) if isinstance(agent, RuleControl) else
              decode_legal_action(agent.select_action(encode_board(board), legal), legal))
    mates = immediate_mates(board, legal)
    return (mates[0] if hybrid and mates else neural), neural, mates


def play_game(agent, color, hybrid, max_decisions=150):
    """Same environment, opening, opponent and horizon as the historical loop.

    No replay or training API is used. Rewards cannot influence greedy play.
    The opponent still moves after the final learner decision unless terminal.
    """
    env, opponent = ChessEnv(), RandomAgent()
    env.reset()
    decisions, opportunities = 0, []
    if color == chess.BLACK:
        env.step(opponent.select_move(env.legal_moves()))
    while not env.done and decisions < max_decisions:
        assert env.board.turn == color
        move, neural, mates = select_move(agent, env.board, hybrid)
        if mates:
            opportunities.append(dict(
                ply=len(env.board.move_stack), fen=env.board.fen(),
                mates=[m.uci() for m in mates], neural=neural.uci(),
                played=move.uci(), selected=move in mates, neural_selected=neural in mates,
            ))
        env.step(move)
        decisions += 1
        if not env.done:
            env.step(opponent.select_move(env.legal_moves()))
    terminal = env.board.outcome(claim_draw=False)
    outcome = ("truncated" if terminal is None else "draw" if terminal.winner is None
               else "win" if terminal.winner == color else "loss")
    row = dict(
        color="white" if color else "black", outcome=outcome,
        reason=terminal.termination.name if terminal else "HORIZON",
        agent_steps=decisions, plies=len(env.board.move_stack),
        final_material=material_balance(env.board, color),
        final_total_material=total_material(env.board), final_fen=env.board.fen(),
        claimable_threefold=not env.done and env.board.can_claim_threefold_repetition(),
        claimable_fifty=not env.done and env.board.can_claim_fifty_moves(),
        mate_opportunities=len(opportunities),
        mates_selected=sum(x["selected"] for x in opportunities),
        interventions=len(opportunities) if hybrid else 0,
        interventions_neural_already_mated=sum(x["neural_selected"] for x in opportunities) if hybrid else 0,
        interventions_neural_missed=sum(not x["neural_selected"] for x in opportunities) if hybrid else 0,
        opportunities=opportunities,
    )
    game = chess.pgn.Game.from_board(env.board)
    game.headers.update(White="Hybrid" if color and hybrid else "Neural" if color else "RandomAgent",
                        Black="RandomAgent" if color else "Hybrid" if hybrid else "Neural",
                        Outcome=outcome, Termination=row["reason"])
    nodes = list(game.mainline())
    for event in opportunities:
        nodes[event["ply"]].comment = (
            f"Immediate mates: {','.join(event['mates'])}; neural: {event['neural']}; "
            f"played: {event['played']}; hybrid: {hybrid}"
        )
    return row, game


def aggregate(rows):
    counts = Counter(r["outcome"] for r in rows)
    reasons = Counter(r["reason"] for r in rows if r["outcome"] == "draw")
    truncated = [r for r in rows if r["outcome"] == "truncated"]
    summary = dict(
        games=len(rows), wins=counts["win"], draws=counts["draw"], losses=counts["loss"],
        truncated=counts["truncated"], win_rate=counts["win"] / len(rows),
        mean_agent_decisions=sum(r["agent_steps"] for r in rows) / len(rows),
        mean_final_material=sum(r["final_material"] for r in rows) / len(rows),
        fivefold_repetitions=reasons.pop("FIVEFOLD_REPETITION", 0),
        stalemates=reasons.pop("STALEMATE", 0), other_draw_reasons=dict(reasons),
        games_with_mate=sum(bool(r["mate_opportunities"]) for r in rows),
        truncated_claimable_threefold=sum(r["claimable_threefold"] for r in truncated),
        truncated_claimable_fifty_moves=sum(r["claimable_fifty"] for r in truncated),
        truncated_without_claimable_draw=sum(not r["claimable_threefold"] and not r["claimable_fifty"] for r in truncated),
    )
    for key in ("mate_opportunities", "mates_selected", "interventions",
                "interventions_neural_already_mated", "interventions_neural_missed"):
        summary[key] = sum(r[key] for r in rows)
    summary["mate_selection_rate"] = (summary["mates_selected"] / summary["mate_opportunities"]
                                      if summary["mate_opportunities"] else None)
    # Counterfactual on recorded baseline prefixes, NOT actual hybrid outcomes.
    summary["retrospective_first_mate_wins"] = sum(
        r["outcome"] == "win" or bool(r["mate_opportunities"]) for r in rows)
    for suffix, key, absolute in (("total_material", "final_total_material", False),
                                  ("material_balance", "final_material", False),
                                  ("absolute_material_balance", "final_material", True)):
        summary[f"truncated_average_{suffix}"] = (
            sum(abs(r[key]) if absolute else r[key] for r in truncated) / len(truncated)
            if truncated else None)
    return summary


def evaluate_block(agent, seed, hybrid, output, per_color=50, max_decisions=150):
    output.mkdir(parents=True, exist_ok=False)
    rows, representatives, categories, counterfactuals = [], [], set(), []
    started = time.perf_counter()
    with evaluation_only(agent), (output / "games.jsonl").open("x", encoding="utf-8") as stream:
        random.seed(seed)
        for number in range(1, 2 * per_color + 1):
            row, game = play_game(agent, number <= per_color, hybrid, max_decisions)
            row.update(number=number, seed=seed, condition="hybrid" if hybrid else "neural")
            game.headers.update(EvaluationSeed=str(seed), Round=str(number), Condition=row["condition"])
            pgn = str(game) + "\n"
            (output / f"game_{number:03d}.pgn").write_text(pgn, encoding="utf-8")
            category = (row["color"], row["outcome"], row["reason"], bool(row["interventions_neural_missed"]))
            if category not in categories:
                representatives.append(pgn)
                categories.add(category)
            if not hybrid and row["opportunities"]:
                first = row["opportunities"][0]
                board = game.board()
                for move in list(game.mainline_moves())[:first["ply"]]:
                    board.push(move)
                board.push_uci(first["mates"][0])
                assert board.is_checkmate() and board.outcome().winner == (number <= per_color)
                if len(counterfactuals) < 4:
                    prefix = chess.pgn.Game.from_board(board)
                    prefix.headers.update(Event="Retrospective baseline prefix, NOT hybrid match",
                                          Round=str(number), EvaluationSeed=str(seed))
                    counterfactuals.append(str(prefix) + "\n")
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    summary = dict(seed=seed, hybrid=hybrid, **aggregate(rows),
                   by_color={c: aggregate([r for r in rows if r["color"] == c]) for c in ("white", "black")},
                   elapsed_seconds=time.perf_counter() - started, state_unchanged=True)
    if hybrid:
        summary.pop("retrospective_first_mate_wins")
        for group in summary["by_color"].values():
            group.pop("retrospective_first_mate_wins")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "representative.pgn").write_text("\n".join(representatives), encoding="utf-8")
    if counterfactuals:
        (output / "retrospective_prefixes.pgn").write_text("\n".join(counterfactuals), encoding="utf-8")
    return summary


def load_agent(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["metadata"].get("architecture") != "spatial":
        raise ValueError("Expected spatial checkpoint")
    agent = StateActionDQNAgent(spatial=True, device=device)
    # Inference loads exactly both saved networks. Saved optimizer/replay/RNG are
    # deliberately never restored, and this script never constructs a replay.
    for name in ("policy_net", "target_net"):
        getattr(agent, name).load_state_dict(checkpoint["agent"][name])
        assert_unchanged(checkpoint["agent"][name],
                         {k: v.cpu() for k, v in getattr(agent, name).state_dict().items()})
    return agent, checkpoint["metadata"]


def compare_historical(actual, expected):
    keys = [k for k in expected if k not in ("seed", "episodes", "elapsed_seconds")]
    # Aggregation order may round weighted material means differently; outcome
    # counts still require exact equality. No tolerance for a different game.
    differences = {k: (expected[k], actual[k]) for k in keys
                   if not (math.isclose(expected[k], actual[k], rel_tol=0., abs_tol=1e-12)
                           if isinstance(expected[k], float) else expected[k] == actual[k])}
    assert actual["games"] == expected["episodes"]
    return differences


def paired_manifest(blocks=10, per_color=50):
    rng = random.Random(PAIRED_MASTER_SEED)
    manifest = [dict(block=block, number=number, color="white" if number <= per_color else "black",
                     seed=rng.getrandbits(63))
                for block in range(1, blocks + 1) for number in range(1, 2 * per_color + 1)]
    assert len({r["seed"] for r in manifest}) == len(manifest)
    return manifest


def play_seeded_game(agent, entry, hybrid, max_decisions=150):
    """No completed game can consume random numbers belonging to another game."""
    with isolated_rng():
        seed = entry["seed"]
        if isinstance(agent, RuleControl):
            agent.rng.seed(f"04C:learner:{seed}")
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)  # Seeds CPU and all CUDA generators.
        fingerprint = hashlib.sha256(repr(random.getstate()).encode())
        fingerprint.update(np.random.get_state()[1].tobytes())
        fingerprint.update(torch.get_rng_state().numpy().tobytes())
        for state in torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []:
            fingerprint.update(state.numpy().tobytes())
        row, game = play_game(agent, entry["color"] == "white", hybrid, max_decisions)
    row.update(entry, condition="hybrid" if hybrid else "neural", initial_rng_sha256=fingerprint.hexdigest())
    game.headers.update(Block=str(entry["block"]), Round=str(entry["number"]),
                        EvaluationSeed=str(seed), Condition=row["condition"])
    return row, game


def verify_pair(neural, hybrid, neural_game, hybrid_game):
    """Fail closed on any divergence not explained by the first immediate mate."""
    for key in ("seed", "color", "block", "number", "initial_rng_sha256"):
        assert neural[key] == hybrid[key], f"Different pair {key}"
    assert neural_game.board().fen() == hybrid_game.board().fen() == chess.STARTING_FEN
    a, b = list(neural_game.mainline_moves()), list(hybrid_game.mainline_moves())
    for row, game in ((neural, neural_game), (hybrid, hybrid_game)):
        assert game.end().board().fen() == row["final_fen"]
    first = neural["opportunities"][0] if neural["opportunities"] else None
    if first is None:
        assert a == b, "Unexpected divergence without mate"
        assert neural["outcome"] == hybrid["outcome"]
        assert not hybrid["opportunities"]
    else:
        ply = first["ply"]
        assert a[:ply] == b[:ply], "Unexpected divergence before first mate"
        assert len(b) == ply + 1, "Hybrid did not stop at first mate"
        board = neural_game.board()
        for move in a[:ply]:
            board.push(move)
        mates = immediate_mates(board, list(board.legal_moves))
        assert board.fen() == first["fen"] and mates
        assert [m.uci() for m in mates] == first["mates"]
        assert b[ply] == mates[0]
        assert len(hybrid["opportunities"]) == 1
        event = hybrid["opportunities"][0]
        assert event["ply"] == ply and event["neural"] == a[ply].uci() == first["neural"]
        board.push(b[ply])
        assert board.is_checkmate() and board.outcome().winner == (neural["color"] == "white")
        assert hybrid["outcome"] == "win"
    assert neural["outcome"] != "win" or hybrid["outcome"] == "win", "Original victory lost"
    assert (hybrid["outcome"] == "win") == bool(first), "Win/opportunity mismatch"
    difference = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return dict(block=neural["block"], number=neural["number"], seed=neural["seed"],
                verified=True, first_difference_ply=difference,
                first_mate_decision=first["ply"] // 2 + 1 if first else None,
                converted=neural["outcome"] != "win" and hybrid["outcome"] == "win")


def failure_features(game, color):
    """Descriptive final material and move reversal counts, never action rules.

    A reversal swaps the origin/destination of the learner's immediately previous
    move (ignoring the intervening opponent move). Denominator: ALL learner
    decisions, including the first, which cannot be a reversal.
    """
    board = game.board()
    previous, decisions, reversals = None, 0, 0
    for move in game.mainline_moves():
        if board.turn == color:
            decisions += 1
            reversals += (previous is not None and move.from_square == previous.to_square
                          and move.to_square == previous.from_square)
            previous = move
        board.push(move)
    bare = chess.popcount(board.occupied_co[not color]) == 1 and bool(board.pieces(chess.KING, not color))
    return dict(opponent_bare_king=bare,
                bare_king_with_learner_rook_or_queen=bare and bool(
                    board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color)),
                immediate_reversals=reversals, reversal_fraction=reversals / decisions if decisions else 0.,
                reversal_at_least_30_percent=bool(decisions) and 10 * reversals >= 3 * decisions)


def summarize_failures(rows):
    rows = [r for r in rows if r["outcome"] != "win"]
    reasons = Counter(r["reason"] for r in rows if r["outcome"] == "draw")
    return dict(games=len(rows), fivefold_repetitions=reasons.pop("FIVEFOLD_REPETITION", 0),
                stalemates=reasons.pop("STALEMATE", 0), insufficient_material=reasons.pop("INSUFFICIENT_MATERIAL", 0),
                other_draw_reasons=dict(reasons), truncations=sum(r["outcome"] == "truncated" for r in rows),
                defeats=sum(r["outcome"] == "loss" for r in rows),
                mean_final_material=statistics.mean(r["final_material"] for r in rows) if rows else None,
                median_final_material=statistics.median(r["final_material"] for r in rows) if rows else None,
                **{f"material_at_least_{n}": sum(r["final_material"] >= n for r in rows) for n in (5, 9, 15)},
                **{key: sum(r[key] for r in rows) for key in (
                    "opponent_bare_king", "bare_king_with_learner_rook_or_queen", "reversal_at_least_30_percent")})


def wilson_interval(wins, games):
    z = 1.959963984540054
    p, denominator = wins / games, 1 + z * z / games
    center = (p + z * z / (2 * games)) / denominator
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denominator
    return [max(0., center - half), min(1., center + half)]


def run_paired(output, device):
    """Fixed Experiment 04B; --paired changes no historical default behavior."""
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = CHECKPOINTS["attempt_3"]
    manifest = paired_manifest()
    (output / "seeds.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    before = sha256(checkpoint)
    hashes = dict(checkpoint=str(checkpoint), before=before)
    (output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    config = dict(experiment="04B", master_seed=PAIRED_MASTER_SEED, blocks=10, pairs_per_block=100,
                  games_per_color_per_block=50, max_learner_decisions=150, device=device, epsilon=0.,
                  opponent="RandomAgent", initial_fen=chess.STARTING_FEN,
                  seed_generation="random.Random(master_seed).getrandbits(63); block-major; White then Black",
                  rng="Reset Python, NumPy (seed modulo 2**32), Torch CPU/CUDA before EACH game; restore afterwards",
                  reversal_denominator="all learner decisions; first decision cannot reverse",
                  torch=torch.__version__, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                  source_sha256=sha256(Path(__file__)), started_utc=datetime.now(timezone.utc).isoformat())
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started, all_rows, checks, blocks, representatives = time.perf_counter(), [], [], [], {}
    with (output / "execution.log").open("x", encoding="utf-8") as log:
        def report(message):
            log.write(message + "\n")
            log.flush()
            print(message, flush=True)
        try:
            with isolated_rng():
                agent, _ = load_agent(checkpoint, device)
                with evaluation_only(agent), (output / "games.jsonl").open("x", encoding="utf-8") as games, \
                        (output / "pairing.jsonl").open("x", encoding="utf-8") as pairing:
                    report("Seed manifest saved; evaluation-only controls active")
                    for entry in manifest:
                        folder = output / f"block_{entry['block']:02d}"
                        folder.mkdir(exist_ok=True)
                        pair = []
                        for hybrid in (False, True):
                            row, game = play_seeded_game(agent, entry, hybrid)
                            row.update(failure_features(game, entry["color"] == "white"))
                            path = folder / f"game_{entry['number']:03d}_{row['condition']}.pgn"
                            row["pgn"] = str(path.relative_to(output))
                            path.write_text(str(game) + "\n", encoding="utf-8")
                            games.write(json.dumps(row) + "\n")
                            games.flush()  # Preserve both executions before pairing assertions.
                            pair.append((row, game))
                            all_rows.append(row)
                            if hybrid and row["outcome"] != "win":
                                categories = [row["reason"]]
                                categories += [k for k in ("opponent_bare_king", "bare_king_with_learner_rook_or_queen",
                                                          "reversal_at_least_30_percent") if row[k]]
                                categories += [f"material_at_least_{n}" for n in (5, 9, 15) if row["final_material"] >= n]
                                for category in categories:
                                    representatives.setdefault(category, row["pgn"])
                        check = verify_pair(pair[0][0], pair[1][0], pair[0][1], pair[1][1])
                        pairing.write(json.dumps(check) + "\n")
                        pairing.flush()
                        checks.append(check)
                        if entry["number"] == 100:
                            rows = all_rows[-200:]
                            block = dict(block=entry["block"])
                            for condition in ("neural", "hybrid"):
                                selected = [r for r in rows if r["condition"] == condition]
                                block[condition] = dict(**aggregate(selected), by_color={
                                    c: aggregate([r for r in selected if r["color"] == c]) for c in ("white", "black")})
                            assert block["hybrid"]["wins"] == block["neural"]["games_with_mate"]
                            blocks.append(block)
                            (folder / "summary.json").write_text(json.dumps(block, indent=2), encoding="utf-8")
                            report(f"Block {entry['block']}/10: neural wins={block['neural']['wins']}; hybrid wins={block['hybrid']['wins']}; all 100 pairs verified")
            summary = dict(blocks=blocks, pairing_verified=len(checks), actual_game_executions=len(all_rows),
                           converted_games=sum(c["converted"] for c in checks), state_unchanged=True)
            for condition in ("neural", "hybrid"):
                rows = [r for r in all_rows if r["condition"] == condition]
                summary[condition] = dict(**aggregate(rows), by_color={
                    c: aggregate([r for r in rows if r["color"] == c]) for c in ("white", "black")})
            first = [c["first_mate_decision"] for c in checks if c["first_mate_decision"] is not None]
            rates = [b["hybrid"]["win_rate"] for b in blocks]
            summary.update(hybrid_wilson_95=wilson_interval(summary["hybrid"]["wins"], 1000),
                           blocks_at_least_70_wins=sum(b["hybrid"]["wins"] >= 70 for b in blocks),
                           block_win_rate=dict(mean=statistics.mean(rates), minimum=min(rates), maximum=max(rates)),
                           first_mate_decision=dict(count=len(first), mean=statistics.mean(first) if first else None,
                               median=statistics.median(first) if first else None,
                               histogram=dict(sorted(Counter(first).items()))),
                           hybrid_failures=summarize_failures([r for r in all_rows if r["condition"] == "hybrid"]))
            assert summary["hybrid"]["wins"] == summary["neural"]["games_with_mate"]
            summary["elapsed_seconds"] = time.perf_counter() - started
            (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (output / "representatives.json").write_text(json.dumps(representatives, indent=2), encoding="utf-8")
            (output / "representative_failures.pgn").write_text("\n\n".join(
                (output / path).read_text(encoding="utf-8") for path in dict.fromkeys(representatives.values())), encoding="utf-8")
            metric_rows = [dict(block=b["block"], condition=c, color=color, **values)
                           for b in blocks for c in ("neural", "hybrid")
                           for color, values in b[c]["by_color"].items()]
            with (output / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
                writer.writeheader()
                writer.writerows(metric_rows)
            report("Completed 2000 executions; all 1000 pairs verified")
        except BaseException:
            report(traceback.format_exc())
            raise
        finally:
            hashes.update(after=sha256(checkpoint))
            hashes["unchanged"] = hashes["before"] == hashes["after"]
            (output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
            assert hashes["unchanged"]
    return summary


class RuleControl:
    """Evaluation-only random/capture proposals with a private learner stream."""

    def __init__(self, capture=False):
        self.capture = capture
        self.rng = random.Random(0)
        self.random_agent = RandomAgent()

    def choose(self, board, legal):
        random.random()  # Match the neural epsilon-zero selector's opponent-stream draw.
        candidates = legal
        if self.capture:
            captures = [(move, PIECE_VALUES[chess.PAWN if board.is_en_passant(move)
                         else board.piece_type_at(move.to_square)])
                        for move in legal if board.is_capture(move)]
            if captures:
                highest = max(value for _, value in captures)
                candidates = [move for move, value in captures if value == highest]
        # Call the unmodified RandomAgent; its random.choice is isolated from the
        # opponent's global Python stream. A/B use exactly the same private seed.
        opponent_state = random.getstate()
        random.setstate(self.rng.getstate())
        try:
            return self.random_agent.select_move(candidates)
        finally:
            self.rng.setstate(random.getstate())
            random.setstate(opponent_state)


def control_summary(rows):
    result = dict(**aggregate(rows), wilson_95=wilson_interval(sum(r["outcome"] == "win" for r in rows), len(rows)),
                  by_color={c: aggregate([r for r in rows if r["color"] == c]) for c in ("white", "black")})
    result["blocks"] = [dict(block=n, **aggregate([r for r in rows if r["block"] == n]), by_color={
        c: aggregate([r for r in rows if r["block"] == n and r["color"] == c]) for c in ("white", "black")})
        for n in sorted({r["block"] for r in rows})]
    result["blocks_at_least_70_wins"] = sum(b["wins"] >= 70 for b in result["blocks"])
    return result


def paired_win_difference(left, right):
    """Descriptive right-minus-left differences; only A/B isolate one intervention."""
    assert len(left) == len(right)
    counts = Counter()
    for a, b in zip(left, right):
        assert all(a[k] == b[k] for k in ("block", "number", "seed", "color"))
        counts[(a["outcome"] == "win", b["outcome"] == "win")] += 1
    gain, loss = counts[(False, True)], counts[(True, False)]
    return dict(pairs=len(left), gained_wins=gain, lost_wins=loss,
                difference_percentage_points=100 * (gain - loss) / len(left))


def run_controls(output, source, device):
    """04C: six new controls, reusing G from verified 04B without new G games."""
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / "seeds.json").read_text())
    old = json.loads((source / "results.json").read_text())
    old_config = json.loads((source / "config.json").read_text())
    old_hashes = json.loads((source / "hashes.json").read_text())
    assert manifest == paired_manifest()
    assert old["neural"]["wins"] == 121 and old["hybrid"]["wins"] == 757
    assert old["blocks_at_least_70_wins"] == 10 and old["pairing_verified"] == 1000
    assert old["hybrid_wilson_95"] == wilson_interval(757, 1000)
    assert old_config["initial_fen"] == chess.STARTING_FEN and old_config["master_seed"] == PAIRED_MASTER_SEED
    assert old_config["max_learner_decisions"] == 150 and old_config["epsilon"] == 0.
    assert old_config["device"] == device, "G reuse requires the same neural inference device"
    hashes = {name: dict(path=str(path), before=sha256(path)) for name, path in CHECKPOINTS.items()}
    assert hashes["attempt_3"]["before"] == old_hashes["before"] == old_hashes["after"]
    g = [json.loads(line) for line in (source / "games.jsonl").read_text().splitlines()
         if json.loads(line)["condition"] == "hybrid"]
    assert len(g) == 1000 and all(all(row[k] == e[k] for k in e) for row, e in zip(g, manifest))
    assert aggregate(g)["wins"] == old["hybrid"]["wins"]
    config = dict(experiment="04C", source_04b=str(source), neural_device=device, rule_device="cpu",
                  master_seed=PAIRED_MASTER_SEED, games_per_new_policy=1000, max_learner_decisions=150,
                  policies=dict(A="RandomAgent", B="RandomAgent + mate", C="highest-value capture + mate",
                                D="seed-42 fresh spatial reference + mate", E="attempt 1 + mate",
                                F="attempt 2 + mate", G="attempt 3 + mate (reused 04B)"),
                  learner_rng="Rules: private random.Random('04C:learner:{seed}'); neural: unchanged 04B",
                  opponent_rng="Global random.seed(game seed); one random.random per learner decision as in 04B",
                  initialization="Seed 42, original construction recipe; no saved initial weights: fresh reference, not certified historical weights",
                  seed_manifest_sha256=sha256(source / "seeds.json"), source_sha256=sha256(Path(__file__)),
                  started_utc=datetime.now(timezone.utc).isoformat())
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "seeds.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    results, rows_by_policy, a_games = {"G": control_summary(g)}, {"G": g}, []
    results["G"].update(reused=True, elapsed_seconds=None, source=str(source))
    started, budget_warned = time.perf_counter(), False
    with (output / "execution.log").open("x", encoding="utf-8") as log:
        def report(message):
            log.write(message + "\n")
            log.flush()
            print(message, flush=True)
        try:
            with isolated_rng():
                # The two demonstration checkpoints document the original seed.
                parent = torch.load(CHECKPOINTS["attempt_1"], map_location="cpu", weights_only=False)
                assert parent["metadata"]["settings"]["seed"] == 42
                del parent
                for policy in "ABCDEF":
                    if policy in "ABC":
                        agent = RuleControl(capture=policy == "C")
                    elif policy == "D":
                        random.seed(42)
                        np.random.seed(42)
                        torch.manual_seed(42)
                        agent = StateActionDQNAgent(spatial=True, device=device, lr=.0001, gamma=.99, epsilon=0.)
                        digest = hashlib.sha256()
                        for tensor in agent.policy_net.state_dict().values():
                            digest.update(tensor.detach().cpu().numpy().tobytes())
                        config["reference_policy_tensor_sha256"] = digest.hexdigest()
                        (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
                    else:
                        agent, _ = load_agent(CHECKPOINTS["attempt_1" if policy == "E" else "attempt_2"], device)
                    folder = output / policy
                    folder.mkdir()
                    rows, representatives = [], set()
                    policy_started = time.perf_counter()
                    context = isolated_rng() if isinstance(agent, RuleControl) else evaluation_only(agent)
                    with context, (folder / "games.jsonl").open("x", encoding="utf-8") as stream, \
                            (folder / "representative.pgn").open("x", encoding="utf-8") as pgns:
                        for entry in manifest:
                            row, game = play_seeded_game(agent, entry, policy != "A")
                            row["policy"] = policy
                            game.headers["Policy"] = config["policies"][policy]
                            game.headers["White" if entry["color"] == "white" else "Black"] = config["policies"][policy]
                            row["moves"] = [move.uci() for move in game.mainline_moves()]
                            assert row["agent_steps"] <= 150 and len(row["moves"]) == row["plies"]
                            stream.write(json.dumps(row) + "\n")
                            stream.flush()
                            rows.append(row)
                            if policy == "A":
                                a_games.append(game)
                            if policy == "B":
                                check = verify_pair(rows_by_policy["A"][len(rows)-1], row, a_games[len(rows)-1], game)
                                with (output / "random_pairing.jsonl").open("a", encoding="utf-8") as pairs:
                                    pairs.write(json.dumps(check) + "\n")
                            category = (row["color"], row["reason"], row["outcome"])
                            if category not in representatives:
                                pgns.write(str(game) + "\n\n")
                                representatives.add(category)
                            if entry["number"] == 100:
                                block = control_summary(rows[-100:])
                                (folder / f"block_{entry['block']:02d}.json").write_text(json.dumps(block, indent=2), encoding="utf-8")
                                elapsed = time.perf_counter() - started
                                log.write(f"{policy} block {entry['block']}/10 saved; elapsed={elapsed:.2f}s\n")
                                log.flush()
                                if elapsed > 2700 and not budget_warned:
                                    report("45-minute planning budget exceeded; completed blocks preserved; continuing fixed remaining games without restart")
                                    budget_warned = True
                    results[policy] = control_summary(rows)
                    results[policy].update(elapsed_seconds=time.perf_counter()-policy_started,
                                           games_per_second=1000/(time.perf_counter()-policy_started))
                    rows_by_policy[policy] = rows
                    if policy == "B":
                        a_games.clear()
                    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                    report(f"{policy}: W/D/L/T={results[policy]['wins']}/{results[policy]['draws']}/{results[policy]['losses']}/{results[policy]['truncated']}; seconds={results[policy]['elapsed_seconds']:.2f}")
                    del agent
            comparisons = {f"{a}_to_{b}": paired_win_difference(rows_by_policy[a], rows_by_policy[b])
                           for a, b in (("A", "B"), ("B", "G"), ("C", "G"), ("D", "E"), ("D", "F"), ("D", "G"), ("E", "G"), ("F", "G"))}
            (output / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
            timing = dict(elapsed_seconds=time.perf_counter()-started, new_games=6000, reused_games=1000,
                          random_pairs_verified=1000, planning_budget_exceeded=budget_warned)
            (output / "execution.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
            report(f"Completed 6000 new games; reused 1000 G games; elapsed={timing['elapsed_seconds']:.2f}s")
        except BaseException:
            report(traceback.format_exc())
            raise
        finally:
            for name, path in CHECKPOINTS.items():
                hashes[name].update(after=sha256(path))
                assert hashes[name]["before"] == hashes[name]["after"]
            (output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/evaluations") /
                        datetime.now().strftime("mate_override_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--paired", action="store_true", help="Run fixed Experiment 04B on attempt 3 only")
    parser.add_argument("--controls", type=Path, help="Run 04C using this completed 04B directory")
    args = parser.parse_args(argv)
    if args.controls:
        if args.paired:
            parser.error("--paired and --controls are mutually exclusive")
        return run_controls(args.output, args.controls, args.device)
    if args.paired:
        return run_paired(args.output, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(seeds=SEEDS, games_per_color=50, max_learner_decisions=150,
                  opponent="RandomAgent", device=args.device, torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                  epsilon=0., override="first legal immediate checkmate; no deeper search",
                  rng="seed once per block; white then black; not game-by-game paired",
                  target_wins_each_block=70, improvement_threshold_percentage_points=25,
                  started_utc=datetime.now(timezone.utc).isoformat())
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started, agents, results, hashes = time.perf_counter(), {}, {}, {}
    with (args.output / "execution.log").open("x", encoding="utf-8") as log:
        def report(message):
            log.write(message + "\n")
            log.flush()
            print(message, flush=True)
        try:
            with isolated_rng():
                for name, path in CHECKPOINTS.items():
                    if not path.is_file():
                        report(f"Unavailable checkpoint: {path}")
                        results[name] = {"unavailable": str(path)}
                        continue
                    hashes[name] = dict(path=str(path), before=sha256(path))
                    (args.output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
                    agent, metadata = load_agent(path, args.device)
                    agents[name] = agent
                    results[name] = {"neural": [], "hybrid": []}
                    expected = {r["seed"]: r for r in metadata["final_evaluation"]}
                    for seed in SEEDS:
                        summary = evaluate_block(agent, seed, False, args.output / name / f"neural_{seed}")
                        differences = compare_historical(summary, expected[seed])
                        summary["historical_differences"] = differences
                        results[name]["neural"].append(summary)
                        report(f"Baseline {name} seed={seed}: W/D/L/T={summary['wins']}/{summary['draws']}/{summary['losses']}/{summary['truncated']}; differences={differences}")
                        if differences:
                            raise RuntimeError("Historical baseline differs; investigate before hybrid evaluation")
                report("All available historical baselines verified")
                for name, agent in agents.items():
                    for seed in SEEDS:
                        summary = evaluate_block(agent, seed, True, args.output / name / f"hybrid_{seed}")
                        results[name]["hybrid"].append(summary)
                        report(f"Hybrid {name} seed={seed}: W/D/L/T={summary['wins']}/{summary['draws']}/{summary['losses']}/{summary['truncated']}")
                    results[name]["target_met"] = all(r["wins"] >= 70 for r in results[name]["hybrid"])
                    results[name]["improvement_percentage_points"] = (
                        sum(r["wins"] for r in results[name]["hybrid"]) -
                        sum(r["wins"] for r in results[name]["neural"])) / 2
                report("Experiment completed")
        except BaseException:
            report(traceback.format_exc())
            raise
        finally:
            for name, entry in hashes.items():
                entry["after"] = sha256(CHECKPOINTS[name])
                entry["unchanged"] = entry["before"] == entry["after"]
            (args.output / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
            (args.output / "results.json").write_text(json.dumps(dict(
                results=results, elapsed_seconds=time.perf_counter() - started,
                ended_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding="utf-8")
            assert all(entry["unchanged"] for entry in hashes.values())
    return results


if __name__ == "__main__":
    main()
