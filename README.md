# Chess RL

Educational chess reinforcement-learning project built around DQN variants and `python-chess`.

The repository currently keeps two model approaches in parallel: the original fixed-output `DQNCNN`, which is the model used by the main frozen-opponent self-play workflow, and an experimental explicit `StateActionDQN`. The State-Action path supports sustained end-to-end RandomAgent training and has completed reproducible 100-episode and 500-episode CPU probes, but it has not replaced the original model and has not demonstrated reliable playing strength.

## Current capabilities

- Chess environment backed by `python-chess`.
- Absolute 18 × 8 × 8 board encoding: 12 piece planes plus four castling-right planes, en-passant target and side to move.
- Fixed 4272-action encoding with distinct queen, rook, bishop and knight promotions.
- Legal-action filtering for exploration and greedy action selection.
- Original CNN DQN with policy and target networks.
- Experimental explicit State-Action DQN and parallel spatial variant with destination-square features, both using a shared `Q(s, a)` head.
- Reproducible State-Action probe with balanced greedy pre/post evaluation, fixed seeds, selectable standard/spatial architecture and explicit CPU/CUDA device selection.
- Replay buffer with Prioritized Experience Replay (PER), importance-sampling weights and TD-error priority updates.
- DQN-vs-RandomAgent episodes and generic DQN-vs-opponent episode execution.
- Multi-episode training with alternating learner color.
- Frozen-policy self-play for the original `DQNCNN` agent.
- Independent target-network and frozen-opponent synchronization.
- Agent-perspective learning rewards while the board representation remains absolute.
- Material reward shaping, a small non-terminal step penalty and a separate artificial-truncation penalty.
- Training summaries that classify chess outcomes from the actual game result rather than from shaped reward.
- Periodic checkpoints and replay-buffer persistence. The original DQN main workflow supports automatic resume from `checkpoints/latest.pt`.
- The experimental State-Action probe saves checkpoints every 25 completed episodes in a unique directory per execution under `checkpoints/state_action_probe/<run_id>/`. It supports explicit resume with `--resume`, restoring the agent, optimizer, epsilon, replay buffer, terminal labels and RNG state. Cumulative episode numbering is preserved for resumed probe runs. Resume requires matching architecture and training configuration. `--episodes` specifies additional episodes when resuming.

- Balanced White/Black evaluation against `RandomAgent` and evaluation-based `checkpoints/best.pt` selection.
- Truncation diagnostics and greedy PGN export to `checkpoints/evaluation_game.pgn`.
- Automated tests covering the environment, encoders, agents, replay, training, self-play, checkpointing, diagnostics and both DQN model families.
- Truncation diagnostics covering claimable draws and final material state.
- One final State-Action greedy diagnostic game, regardless of outcome,
  included as a delimited PGN block in console output (and captured logs).
- Diagnostic State-Action greedy-choice inspection with best-Q and
  best-vs-second-best Q-value gap reporting.
- Final-replay and exact diagnostic-game Bellman-target / TD-error analysis.
- Verified reconstruction of all 150 learner decisions in the saved truncated
  greedy game against the final policy.
- Replay-diversity diagnostics covering unique encoded states, unique actions,
  unique state-action pairs, exact repetition and action concentration.

## Installation

The package uses the `src/` layout and is configured by `pyproject.toml` as version `0.9.5`.

The repository metadata currently does not declare runtime dependencies. A working development environment therefore needs the project installed/importable plus the libraries used by the source and tests, notably PyTorch, `python-chess`, NumPy and pytest.

## Running training

From an environment in which `chess_rl` and its dependencies are available:

```bash
python -m chess_rl.training.train_dqn
```

`main()` currently:

1. creates the original `DQNAgent`, a `RandomAgent` benchmark and a replay buffer;
2. loads `checkpoints/latest.pt` when it exists;
3. creates a frozen copy of the loaded/current policy for self-play;
4. trains for 100 episodes with a 150 learner-step horizon, alternating White and Black;
5. uses batch size 32 and starts replay training at 1000 stored transitions;
6. synchronizes the target network every 10 completed episodes;
7. saves `latest.pt`, evaluates against `RandomAgent`, and refreshes the frozen opponent every 25 completed episodes;
8. keeps `best.pt` only when the balanced RandomAgent evaluation score strictly improves;
9. builds the final console metrics through the existing `TrainingSummary` infrastructure;
10. writes one final greedy diagnostic game to `checkpoints/evaluation_game.pgn`.

The balanced evaluation score is `(wins + 0.5 * draws) / episodes`; truncated games score zero.

## Current limitations

- The repository does not establish that either model has learned reliable chess-playing strength.
- The documented diagnostic history reports a high truncation rate and non-progressing greedy play for the original DQN despite several learning-signal experiments.
- `RandomAgent` is only a provisional stable benchmark, not a strong chess benchmark.
- Reproducible State-Action probes at 100 and 500 training episodes do not establish reliable playing strength.
- The balanced greedy RandomAgent score was `0.113` after both 100 and 500 training episodes, while truncation remained very high (`29/40` and `32/40` respectively).
- The State-Action agent is not integrated into the frozen-opponent self-play path used by `main()`.
- Board encoding omits repetition history and move counters and remains absolute rather than agent-relative.
- The experimental State-Action probe persists RNG state and cumulative completed-episode metadata for explicit resume. Exact equivalence between uninterrupted and resumed training remains unverified.
- Explicit CPU/CUDA selection is available for the experimental State-Action probe, not the original `main()` self-play workflow. A CUDA-enabled PyTorch build and compatible NVIDIA GPU are required for `--device cuda`.
- Runtime dependencies are not declared in `pyproject.toml`.

## Current objective

The immediate priority is an agent that consistently defeats RandomAgent, using
demonstration-assisted DQN with the existing Spatial State-Action architecture.
Playing strength takes priority over infrastructure completeness and test count.
The reusable reward composition is
implemented, along with human PGN and Lichess tactical puzzle ingestion. Milestone
4.1 adds a standalone mathematical multi-positive preference loss in
[demonstration_loss.py](src/chess_rl/training/demonstration_loss.py). Milestone 4.2
adds [prepare_accepted_actions()](src/chess_rl/training/demonstration_actions.py).
Milestone 4.3 combined TD/preference updates are complete and independently approved;
the final implementation passed **903 tests**. No demonstration training command
exists yet. The next proposed increment is a small local-data training/evaluation
runner, not a generalized dataset framework. The approved policy and intentional incomplete supervision
are described in [ARCHITECTURE.md](ARCHITECTURE.md); no chess search is planned.

Supported sources are standard human PGNs (including completed resignations without
invented terminal rewards) and Lichess mate-in-one/two/three puzzle CSVs. Preserve
human, tactical and ordinary agent-generated experience as distinct sources.
Endgame tablebase demonstrations may be considered later.

The sequence is reward extraction, PGN ingestion, puzzle ingestion, demonstration
loss, dataset preparation, pretraining/evaluation, then continued RL with both
demonstrations and online experience. See [ROADMAP.md](ROADMAP.md).
There is a maximum budget of three controlled training attempts; none has run.
No demonstration-assisted training or resulting strength improvement is reported. Actual full-game
strength improvement is the success criterion; approximately 1200 Elo is a
longer-term objective, not a rating achieved by this project. The detailed
acceptance policy and limitations are in [ARCHITECTURE.md](ARCHITECTURE.md).

Historical commands below describe existing capabilities, not a request to rerun
experiments. The completed ranking run achieved 10/141 greedy mates; specialized
KQK pair fitting did not establish reliable global mate selection or general strength.

## Demonstration ingestion

[iter_pgn_demonstrations(stream, source=...)](src/chess_rl/training/demonstrations.py)
reads one standard initial-position game at a time and yields a `DemonstrationGame`
or `RejectedGame`. Both players contribute complete same-player transitions.
[iter_lichess_puzzles(stream, source=...)](src/chess_rl/training/puzzle_demonstrations.py)
reads Lichess CSV rows and yields a `DemonstrationPuzzle` or `RejectedPuzzle` for
selected `mateIn1`, `mateIn2` and `mateIn3` rows; other themes are skipped.
Required columns are `PuzzleId`, `FEN`, `Moves` and `Themes`; `Rating` is optional.

Callers own the text streams and their encoding; open CSV files with `newline=""`.
Each item is validated completely before any demonstrations are returned. Rejected
items carry provenance and a reason; ambiguous framing stops iteration, and I/O
or decoding failures propagate. No replay insertion or training occurs.

Records retain identity, original metadata and all legal actions without negative
labels. Puzzle lines must end in actual checkmate by the solver; validation does
not prove shortest forced mate. History before a puzzle FEN is unavailable.
See [ARCHITECTURE.md](ARCHITECTURE.md) for exact transition and recovery semantics.

## Demonstration accepted actions

`prepare_accepted_actions(game_or_puzzle)` returns one tuple of accepted action IDs
per original demonstration, preserving record and legal-action order. Human records
accept only the recorded move; tactical records also accept every immediate checkmate.
Prepare before repeated optimization updates and preserve the positional association
when sampling later. It does not construct masks, sample data or train a model.
Stored and reconstructed tactical state tensors must share a device; no implicit
transfers occur. Ordinary ingestion produces CPU tensors under normal PyTorch
default-device configuration. See ARCHITECTURE.md for validation and limitations.

## Demonstration updates (milestone 4.3)

`StateActionDQNAgent.train_demonstration_step(batch, *, margin, preference_weight)`
accepts `(DemonstrationTransition, accepted_action_ids)` pairs. It combines mean
recorded-action squared TD error with the weighted mean per-record preference loss
in one backward pass and optimizer step. Explicit margin/weight arguments are
required; zero weight is a TD-only control. Returned metrics contain total, TD and
unweighted preference losses and absolute recorded-action TD errors in batch order.

Observations must be finite dense float32 `(18, 8, 8)` CPU/CUDA tensors without
gradients. Nonterminal next states must share a device before stacking. The caller
owns data selection, provenance, target synchronization and checkpoint scheduling.
See [ARCHITECTURE.md](ARCHITECTURE.md#combined-demonstration-and-td-update-milestone-43)
for validation, numerical limits and deferred experimental risks. This API has not
yet been used for an experimental demonstration-assisted training run.

## Experimental spatial diagnostic probe

Run the experimental State-Action probe as a Python module from the repository root:

```powershell
# New CUDA training run (25 episodes)
python -m scripts.run_state_action_probe --architecture spatial --device cuda --episodes 25

# Resume for 25 additional episodes
python -m scripts.run_state_action_probe --architecture spatial --device cuda --episodes 25 --resume "checkpoints/state_action_probe/<run_id>/episode_25.pt"
```

Replace `<run_id>` with the actual run directory. A CUDA-enabled PyTorch installation and compatible NVIDIA GPU are required for CUDA execution. Use `--device cpu` for CPU execution.

A resumed run saves checkpoints in the original run directory and preserves cumulative episode numbering. Resume compatibility checks cover the architecture and training configuration. Exact numerical equivalence between uninterrupted and resumed training has not yet been established.

The probe supports command-line configuration of architecture (spatial or standard), training episode count and device (cpu or cuda). The defaults are spatial, 100 episodes and CPU.

For example:

python scripts/run_state_action_probe.py --episodes 100 --architecture spatial --device cpu

# CUDA-enabled PyTorch and compatible NVIDIA GPU required:
python scripts/run_state_action_probe.py --episodes 100 --architecture spatial --device cuda

The probe prints the effective architecture, truncation-bootstrapping setting, random seeds, evaluation settings, replay capacity and training parameters before execution.

This diagnostic workflow is separate from the original DQNCNN self-play main() workflow. Other experiment parameters remain defined in the script.

The 100-episode spatial result and its limitations are recorded in TRAINING_STATUS.md and DIAGNOSTICS.md.


## Experimental mate-in-one learning

The repository includes a diagnostic experiment for training the
spatial State-Action DQN to select immediate checkmates in generated
king-and-queen versus king positions.

The agent selects legal moves, receives reward +1 for checkmate
and 0 otherwise, and learns from terminal one-step transitions.

Run the experiment with:

```powershell
python scripts/run_mate_in_one_probe.py --generated --device cuda
```

The current script defaults to 100 training rounds. The documented
50-round experiment achieved 83.5% greedy accuracy on 200 held-out
KQK positions.

This is a specialized learning diagnostic, not a general chess
strength benchmark.

## Controlled KQK mate/stalemate probe

Run from the repository root in the project Python environment:

```powershell
# Evaluation only; no updates (the default).
python -m scripts.run_mate_draw_probe --candidates 1000 --seed 12345 --checkpoint checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt --control-csv diagnostics/mate_bellman_components_0.csv

# Explicit 100-update adjustment of an independent in-memory copy.
python -m scripts.run_mate_draw_probe --candidates 1000 --seed 12345 --updates 100 --checkpoint checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt --control-csv diagnostics/mate_bellman_components_0.csv
```

Without `--checkpoint`, the script only generates and partitions pairs.
`--checkpoint` loads a spatial policy on CPU; `--updates` defaults to zero.
A positive budget loads policy and complete Adam state into an independent
agent and uses a full balanced batch of adjustment-only terminal transitions.
Replay and checkpoint RNG are not restored. No checkpoint is saved or overwritten.

`--control-csv` optionally loads fixed mate/stalemate actions from validated
`terminal_draw` rows, requires a checkpoint, and reports a separate control
with `families=N/A`. Controls never enter the training batch. Measurements are
at 0, 10 and 100 when reached by the budget, without early stopping or selection.

With 1,000 candidates and seed 12345, the split is 506 adjustment / 141 reserved
positions. Fixed-pair preference is distinct from greedy mate selection among
all legal actions. Family separation does not prove independence from original
training. See TRAINING_STATUS.md for the completed run and DIAGNOSTICS.md for
its limitations. These commands are examples, not an instruction to rerun it.
