"""Bounded local PGN/CSV preparation and spatial demonstration training.

Run with --updates 0 to prepare only. Training starts from a fresh model;
this script does not resume, download data, or implement online/mixed replay.
Whole-item hash splits precede flattening. Pool entries retain their parent,
original record and accepted IDs; held-out items are never sampled for updates.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from chess_rl.agents.random_agent import RandomAgent
from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.checkpoint import save_training_checkpoint
from chess_rl.training.demonstration_actions import prepare_accepted_actions
from chess_rl.training.demonstrations import RejectedGame, iter_pgn_demonstrations
from chess_rl.training.puzzle_demonstrations import RejectedPuzzle, iter_lichess_puzzles
from chess_rl.training.train_dqn import evaluate_against_random_both_colors
from chess_rl.utils.replay_buffer import ReplayBuffer


def prepare_data(pgn, puzzles, *, max_games, max_puzzles, max_records, seed, holdout):
    """Keep whole items, capped per source; return pools and serializable evidence.

    Caps include held-out items. Stop before the first item exceeding the record
    cap, without cutting its line. Importers may temporarily buffer one larger
    item; caps bound retained data, not input scan time or parser memory.
    Selection follows file order, not a random sample of the original database.
    """
    pools = {"human": [], "puzzle": []}
    manifest, statistics = [], {}
    for kind, path, limit, reader in (
        ("human", pgn, max_games, iter_pgn_demonstrations),
        ("puzzle", puzzles, max_puzzles, iter_lichess_puzzles),
    ):
        counts = Counter(items=0, records=0, train_records=0, heldout_records=0,
                         rejected=0, duplicates=0, empty=0)
        seen = set()
        if path is not None:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for item in reader(stream, source=str(path.resolve())):
                    if isinstance(item, (RejectedGame, RejectedPuzzle)):
                        counts["rejected"] += 1
                        if counts["rejected"] <= 5:
                            print(f"Rejected {item}", flush=True)
                        continue
                    identity = item.game_id if kind == "human" else item.puzzle_id
                    if identity in seen:
                        counts["duplicates"] += 1
                        continue
                    size = len(item.demonstrations)
                    if not size:
                        counts["empty"] += 1
                        continue
                    if counts["records"] + size > max_records:
                        counts["record_cap_reached"] = 1
                        break
                    seen.add(identity)
                    digest = hashlib.sha256(f"{seed}:{kind}:{identity}".encode()).digest()
                    heldout = int.from_bytes(digest, "big") / 2**256 < holdout
                    split = "heldout" if heldout else "train"
                    counts["items"] += 1
                    counts["records"] += size
                    counts[f"{split}_records"] += size
                    if kind == "puzzle":
                        counts[f"mateIn{item.mate_in}"] += 1
                    manifest.append(dict(
                        kind=kind, identity=identity, source=item.source, split=split,
                        ordinal=item.game_ordinal if kind == "human" else item.row_ordinal,
                        records=size,
                    ))
                    if not heldout:
                        accepted = prepare_accepted_actions(item)
                        pools[kind].extend((item, record, ids) for record, ids in
                                           zip(item.demonstrations, accepted, strict=True))
                    if counts["items"] >= limit or counts["records"] >= max_records:
                        break
        statistics[kind] = dict(counts)
        print(f"Prepared {kind}: {json.dumps(statistics[kind], sort_keys=True)}", flush=True)
    return pools, manifest, statistics


def sample_batch(pools, batch_size, human_fraction, rng):
    """Sample with replacement: source probability, then uniform source record.

    Proportions are expected frequencies, not rounded fixed per-batch quotas.
    Keeping each pool triple intact preserves parent/record/acceptance association.
    """
    batch = []
    for _ in range(batch_size):
        kind = "human" if rng.random() < human_fraction else "puzzle"
        _, record, accepted = rng.choice(pools[kind])
        batch.append((record, accepted))
    return batch


def evaluate(agent, seeds, episodes_per_color, max_agent_steps, phase):
    """Run independent balanced blocks without consuming the sampling RNG."""
    results = []
    previous_rng = random.getstate()
    training = agent.policy_net.training
    agent.policy_net.eval()
    try:
        for seed in seeds:
            random.seed(seed)
            started = time.perf_counter()
            print(f"{phase} evaluation seed={seed} starting", flush=True)
            summary = evaluate_against_random_both_colors(
                ChessEnv(), agent, RandomAgent(), episodes_per_color, max_agent_steps,
            )
            result = dict(seed=seed, **asdict(summary),
                          win_rate=summary.wins / summary.episodes,
                          elapsed_seconds=time.perf_counter() - started)
            results.append(result)
            print(f"{phase} evaluation: {json.dumps(result, sort_keys=True)}", flush=True)
    finally:
        random.setstate(previous_rng)
        agent.policy_net.train(training)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path)
    parser.add_argument("--puzzles", type=Path)
    parser.add_argument("--max-games", type=int, default=300)
    parser.add_argument("--max-puzzles", type=int, default=3000)
    parser.add_argument("--max-records", type=int, default=30000,
                        help="Maximum selected records per source, including held-out items")
    parser.add_argument("--holdout", type=float, default=.1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True, help="0 prepares only")
    parser.add_argument("--human-fraction", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--margin", type=float)
    parser.add_argument("--preference-weight", type=float)
    parser.add_argument("--target-every", type=int)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eval-seeds", type=int, nargs=2)
    parser.add_argument("--eval-per-color", type=int)
    parser.add_argument("--max-agent-steps", type=int, default=150)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.pgn is None and args.puzzles is None:
        parser.error("Supply --pgn and/or --puzzles")
    for path in (args.pgn, args.puzzles):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.updates < 0 or not 0 <= args.holdout < 1:
        parser.error("Require updates >= 0 and 0 <= holdout < 1")
    for name in ("max_games", "max_puzzles", "max_records", "log_every", "max_agent_steps"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if args.updates:
        for name in ("human_fraction", "batch_size", "lr", "gamma", "margin",
                     "preference_weight", "target_every", "eval_seeds", "eval_per_color",
                     "checkpoint"):
            if getattr(args, name) is None:
                parser.error(f"Training requires --{name.replace('_', '-')}")
        for name in ("batch_size", "target_every", "eval_per_color"):
            if getattr(args, name) <= 0:
                parser.error(f"{name} must be positive")
        for name in ("lr", "margin", "preference_weight"):
            value = getattr(args, name)
            represented = torch.tensor(value, dtype=torch.float32)
            if (not torch.isfinite(represented) or value < 0
                    or (name != "preference_weight" and value == 0)
                    or (value > 0 and represented == 0)):
                parser.error(f"{name} must be finite and representable in float32")
        if not 0 <= args.human_fraction <= 1 or not 0 <= args.gamma <= 1:
            parser.error("human-fraction and gamma must be in [0, 1]")
        if len(set(args.eval_seeds)) != 2:
            parser.error("Use two distinct evaluation seeds")
        if args.checkpoint.exists():
            parser.error(f"Checkpoint already exists: {args.checkpoint}")

    started = time.perf_counter()
    pools, manifest, statistics = prepare_data(
        args.pgn, args.puzzles, max_games=args.max_games, max_puzzles=args.max_puzzles,
        max_records=args.max_records, seed=args.seed, holdout=args.holdout,
    )
    preparation_seconds = time.perf_counter() - started
    print(f"Preparation elapsed: {preparation_seconds:.2f}s", flush=True)
    if not args.updates:
        print("Preparation only: no model, optimization, evaluation or checkpoint.", flush=True)
        return statistics
    for kind, proportion in (("human", args.human_fraction), ("puzzle", 1 - args.human_fraction)):
        if proportion > 0 and not pools[kind]:
            parser.error(f"No training records for requested {kind} proportion")

    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    agent = StateActionDQNAgent(spatial=True, device=args.device, lr=args.lr,
                                gamma=args.gamma, epsilon=0.)
    agent.target_net.eval()
    initial = evaluate(agent, args.eval_seeds, args.eval_per_color,
                       args.max_agent_steps, "Initial")
    # Separate timing excludes data preparation and evaluation.
    if agent.device.type == "cuda":
        torch.cuda.synchronize(agent.device)
    started = time.perf_counter()
    totals = [0., 0., 0.]
    interval_count = 0
    for update in range(1, args.updates + 1):
        batch = sample_batch(pools, args.batch_size, args.human_fraction, rng)
        result = agent.train_demonstration_step(
            batch, margin=args.margin, preference_weight=args.preference_weight,
        )
        if update % args.target_every == 0:
            agent.update_target()
        for index, value in enumerate((result.total_loss, result.td_loss, result.preference_loss)):
            totals[index] += value
        interval_count += 1
        if update % args.log_every == 0 or update == args.updates:
            if agent.device.type == "cuda":
                torch.cuda.synchronize(agent.device)
            elapsed = time.perf_counter() - started
            means = [value / interval_count for value in totals]
            print(f"Update {update}/{args.updates} total={means[0]:.6g} "
                  f"td={means[1]:.6g} preference={means[2]:.6g} "
                  f"elapsed={elapsed:.2f}s updates/s={update / elapsed:.3f} "
                  f"records/s={update * args.batch_size / elapsed:.1f}", flush=True)
            totals, interval_count = [0., 0., 0.], 0
    training_seconds = time.perf_counter() - started
    metadata = dict(
        architecture="spatial", updates=args.updates,
        settings={key: str(value) if isinstance(value, Path) else value
                  for key, value in vars(args).items()},
        data=statistics, selected_items=manifest, initial_evaluation=initial,
        preparation_seconds=preparation_seconds, training_seconds=training_seconds,
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Empty replay is only the existing checkpoint schema, never demo storage.
    save_training_checkpoint(str(args.checkpoint), agent, ReplayBuffer(1), metadata)
    print(f"Checkpoint saved: {args.checkpoint}", flush=True)
    final = evaluate(agent, args.eval_seeds, args.eval_per_color,
                     args.max_agent_steps, "Final")
    metadata["final_evaluation"] = final
    metadata["met_win_target"] = all(result["win_rate"] >= .7 for result in final)
    save_training_checkpoint(str(args.checkpoint), agent, ReplayBuffer(1), metadata)
    print(f"70% outright wins in both blocks: {metadata['met_win_target']}", flush=True)
    return metadata


if __name__ == "__main__":
    main()
