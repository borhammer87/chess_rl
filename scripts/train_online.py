"""Approved online continuation protocol; invoking this module starts training.

No demonstration sampling, automatic model selection, or tuning. Final behavior
and held-out tactical comparison uses the retained evaluation-only diagnostic
after the run, with this checkpoint and the preserved parent holdout manifest.
"""

import argparse
from collections import Counter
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
from chess_rl.training.train_dqn import get_episode_outcome, train_against_random
from chess_rl.utils.replay_buffer import ReplayBuffer
from scripts.train_demonstrations import evaluate


CONFIG = dict(
    episodes=2000, max_agent_steps=150, batch_size=32, min_replay_size=1000,
    replay_capacity=10000, lr=0.0001, gamma=0.99,
    epsilon=0.30, epsilon_min=0.05, epsilon_decay=0.998,
    target_update_frequency=10, bootstrap_truncation=True, alternate_colors=True,
    seed=67890, progress_every=25, checkpoint_every=100,
    evaluation_every=1000, eval_seeds=[54321, 98765], eval_per_color=50,
)


def initialize(parent, device):
    """Transfer only policy/target weights; Adam, exploration and replay are new."""
    checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
    if checkpoint["metadata"].get("architecture") != "spatial":
        raise ValueError("Parent checkpoint must use the spatial architecture")
    agent = StateActionDQNAgent(
        spatial=True, device=device, lr=CONFIG["lr"], gamma=CONFIG["gamma"],
        epsilon=CONFIG["epsilon"], epsilon_min=CONFIG["epsilon_min"],
        epsilon_decay=CONFIG["epsilon_decay"],
    )
    agent.policy_net.load_state_dict(checkpoint["agent"]["policy_net"])
    agent.target_net.load_state_dict(checkpoint["agent"]["target_net"])
    agent.target_net.eval()
    return agent, ReplayBuffer(CONFIG["replay_capacity"]), checkpoint["metadata"]


def evaluate_blocks(agent, episode):
    """Reuse greedy evaluation while isolating all training random generators.

    The existing evaluator restores epsilon/mode and uses a separate replay
    whose warm-up cannot be reached. It never calls the optimizer.
    """
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        return evaluate(agent, CONFIG["eval_seeds"], CONFIG["eval_per_color"],
                        CONFIG["max_agent_steps"], f"Episode {episode}")
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def run(parent, output_dir, device):
    agent, replay, parent_metadata = initialize(parent, device)
    # Refuse to reuse a directory containing any previous experiment evidence.
    output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    metadata = dict(
        architecture="spatial", parent_checkpoint=str(parent.resolve()),
        parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        parent_metadata=parent_metadata, training_config=dict(CONFIG, device=device),
        # Keep the existing diagnostic's dataset/holdout lookup contract.
        settings=parent_metadata["settings"], data=parent_metadata["data"],
        selected_items=parent_metadata["selected_items"],
        episodes=0, online_updates=0, evaluations={},
    )
    print("Online configuration: " + json.dumps(metadata["training_config"]), flush=True)
    print("Initialized pretrained policy/target; fresh Adam and online replay.", flush=True)

    def measure(episode):
        blocks = evaluate_blocks(agent, episode)
        metadata["evaluations"][str(episode)] = blocks
        (output_dir / f"evaluation_{episode}.json").write_text(
            json.dumps(blocks, indent=2), encoding="utf-8",
        )
        return blocks

    metadata["initial_evaluation"] = measure(0)
    if agent.device.type == "cuda":
        torch.cuda.synchronize(agent.device)
    started = time.perf_counter()
    evaluation_seconds = 0.0
    interval = []

    def elapsed():
        return time.perf_counter() - started - evaluation_seconds

    def progress(completed, total, result):
        metadata["episodes"] = completed
        metadata["online_updates"] += len(result.training_losses)
        interval.append(result)
        if completed % CONFIG["progress_every"] == 0 or completed == total:
            if agent.device.type == "cuda":
                torch.cuda.synchronize(agent.device)
            losses = [loss for row in interval for loss in row.training_losses]
            row = dict(
                episode=completed, outcomes=dict(Counter(map(get_episode_outcome, interval))),
                mean_decisions=sum(r.agent_steps for r in interval) / len(interval),
                mean_td_loss=sum(losses) / len(losses) if losses else None,
                epsilon=agent.epsilon, replay_size=len(replay),
                updates=metadata["online_updates"], elapsed_seconds=elapsed(),
            )
            row["updates_per_second"] = row["updates"] / row["elapsed_seconds"]
            with (output_dir / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print("Progress: " + json.dumps(row), flush=True)
            interval.clear()

    def save(completed, trained_agent):
        metadata["training_seconds"] = elapsed()
        save_training_checkpoint(
            str(output_dir / f"episode_{completed}.pt"), trained_agent, replay, metadata,
        )

    def evaluation_callback(completed, trained_agent):
        nonlocal evaluation_seconds
        before = time.perf_counter()
        blocks = measure(completed)
        evaluation_seconds += time.perf_counter() - before
        if completed == CONFIG["episodes"]:
            metadata["final_evaluation"] = blocks
            metadata["met_win_target"] = all(
                block["wins"] >= 0.7 * block["episodes"] for block in blocks
            )
        # The training loop already saved before evaluation; retain results too.
        save(completed, trained_agent)

    train_against_random(
        env=ChessEnv(), agent=agent, opponent=RandomAgent(), replay_buffer=replay,
        **{key: CONFIG[key] for key in (
            "episodes", "max_agent_steps", "batch_size", "min_replay_size",
            "target_update_frequency", "alternate_colors", "bootstrap_truncation",
        )},
        progress_callback=progress,
        checkpoint_frequency=CONFIG["checkpoint_every"], checkpoint_callback=save,
        evaluation_frequency=CONFIG["evaluation_every"],
        evaluation_callback=evaluation_callback,
    )
    print(f"Completed: {metadata['met_win_target']=}", flush=True)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path,
                        default=Path("checkpoints/demonstrations/attempt_1.pt"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("checkpoints/online/attempt_3"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if not args.parent.is_file():
        parser.error(f"Parent checkpoint not found: {args.parent}")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    return run(args.parent, args.output_dir, args.device)


if __name__ == "__main__":
    main()
