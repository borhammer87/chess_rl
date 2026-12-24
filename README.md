# Chess RL

Educational chess reinforcement-learning project built around DQN variants and `python-chess`.

The repository currently keeps two model approaches in parallel: the original fixed-output `DQNCNN`, which is the model used by the main frozen-opponent self-play workflow, and an experimental explicit `StateActionDQN`. The State-Action path supports sustained end-to-end RandomAgent training and has completed reproducible 100-episode and 500-episode CPU probes, but it has not replaced the original model. Pure neural strength remains limited; the labeled hybrid results below are separate.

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

The package uses the `src/` layout and is configured by `pyproject.toml` as version `0.10.0`.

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

## Current objective and measured status

The labeled hybrid milestone is achieved: 04B produced 757/1,000 wins against
RandomAgent (all ten blocks >=70; Wilson 95% 72.95-78.26%). Pure neural wins were
121/1,000. Control experiment 04C shows that learning adds value over a fresh
reference/random fallback, but the highest-value-capture+mate control outperforms
the trained hybrid. This is not an Elo estimate or evidence against strong opponents.

Next: propose a small own-game immediate-mate learning study with separated data,
exact labels, unseen-position evaluation and retention checks. No next training is
authorized. See [CURRENT_STATE.md](CURRENT_STATE.md), [ROADMAP.md](ROADMAP.md),
[results](experiments/2026-12-randomagent/README.md) and [rules](PROJECT_RULES.md).

## Evaluation experiments

The standalone evaluator does not change production agents or train networks.
Use NEW output directories; checkpoints/full artifacts remain local and are not
distributed in Git. These commands document completed protocols, not new approval.

```powershell
# 04 historical seeds/blocks (three saved checkpoints, neural and hybrid).
python -m scripts.evaluate_mate_override --device cuda --output checkpoints/evaluations/NEW_04
# 04B fixed master seed, 1,000 pairs on the final online checkpoint.
python -m scripts.evaluate_mate_override --paired --device cuda --output checkpoints/evaluations/NEW_04B
# 04C six new controls; reuse G from a completed compatible 04B directory.
python -m scripts.evaluate_mate_override --controls checkpoints/evaluations/mate_override_04b_20261223_110602 --device cuda --output checkpoints/evaluations/NEW_04C
```

Immediate mates use exact one-ply terminal checks in original legal order. 04C's
capture control uses highest victim value, uniform ties/fallback, and en passant.
Rules are labeled controls, not learned abilities. Random learner choices use a
private stream; opponent RNG consumption follows 04B. Different policies with common
seeds need not share trajectories. D is a single freshly initialized seed-42 reference.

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
for validation, numerical limits and deferred experimental risks. Attempts 1 and 2 used
this API without changing its learning or reward semantics.

## Local demonstration training runner

[scripts/train_demonstrations.py](scripts/train_demonstrations.py) connects the existing
ingestion, accepted-action preparation, spatial agent, checkpoint and balanced-color
RandomAgent evaluation helpers. It starts a fresh model; it does not resume or download
data. Use uncompressed local UTF-8 PGN and standard Lichess puzzle CSV files.
Official exports are available from https://database.lichess.org/; decompress `.zst`
archives externally and keep the selected local inputs fixed for the experiment.

Preparation only (from the repository root, with the chess-rl environment active):

```powershell
python -m scripts.train_demonstrations --pgn data/local/human.pgn --puzzles data/local/puzzles.csv --max-games 300 --max-puzzles 3000 --max-records 30000 --holdout 0.1 --seed 42 --updates 0
```

This reports counts and prepares acceptance without constructing a model, optimizing,
evaluating or writing a checkpoint. Selection follows file order, deduplicates whole
identities and reserves a seeded hash-based holdout before flattening records. Caps
include held-out items; the record cap is per source. An item that would exceed it
stops that source without cutting its line. Importers still buffer one full item.
Rejected items are counted, with the first five reasons per source printed; framing
and I/O failures propagate. Puzzle counts are reported by mate length, without quotas.

Executed attempt 1 command (6 December 2026); **do not rerun without approval**:

```powershell
python -m scripts.train_demonstrations --pgn data/local/human.pgn --puzzles data/local/puzzles.csv --max-games 300 --max-puzzles 3000 --max-records 30000 --holdout 0.1 --seed 42 --updates 5000 --human-fraction 0.75 --batch-size 32 --lr 0.0001 --gamma 0.99 --margin 0.1 --preference-weight 0.1 --target-every 250 --device cuda --log-every 100 --eval-seeds 54321 98765 --eval-per-color 50 --max-agent-steps 150 --checkpoint checkpoints/demonstrations/attempt_1.pt
```

Training hyperparameters and source proportions are explicit. Sampling is with
replacement: 75% human is an expected frequency, not an exact per-batch quota.
Within each source, records are uniform, so longer games contribute more examples.
Acceptance is prepared once, retaining parent/record/accepted-ID association.
Holdout identities are excluded from optimization; no puzzle-accuracy evaluator is added.

Logs report interval-mean losses, cumulative update/record throughput and elapsed
optimization time, excluding preparation and evaluation. CUDA timing synchronizes
at reporting boundaries. Initial and final policies each play two independently seeded
balanced blocks. With the command above, each block is 100 games (50 per color).
Wins, draws, losses and truncations are separate; the experimental target is at least
70% outright wins in **each** block, not a draw-weighted score or a claimed result.

The existing checkpoint format stores model/optimizer/target state, settings, selected
identities/splits and evaluation results. Its replay buffer is empty. The checkpoint
is saved before final evaluation and updated with final metrics afterward; existing
checkpoint paths are rejected. No new dataset format, mixed replay or tuning loop is
introduced. Seeded sampling does not promise bitwise CPU/CUDA equivalence. Whole-item
separation does not remove shared positions or human/puzzle source-game overlap.
Attempt 1 is complete; its checkpoint destination now exists. Complete execution
output is retained in `checkpoints/demonstrations/attempt_1.log`, with the model in
`checkpoints/demonstrations/attempt_1.pt`. All three original attempts are complete; no new optimization is authorized. The runner reports aggregate colors; read-only replay
of its evaluations recovered the color breakdown documented in TRAINING_STATUS.md.

Attempt 2 used the executed command above with only `--preference-weight 1.0`
and `--checkpoint checkpoints/demonstrations/attempt_2.pt` changed. It started
fresh from seed 42, without resuming attempt 1. Its complete log is
[attempt_2.log](checkpoints/demonstrations/attempt_2.log); results and the repeated
evaluation-only diagnostic are recorded in [TRAINING_STATUS.md](TRAINING_STATUS.md).
Both checkpoint destinations now exist; do not overwrite or rerun without approval.

## Online continuation runner (attempt 3 completed)

[scripts/train_online.py](scripts/train_online.py) implements the fixed attempt-3
protocol. The following command completed on 6 December 2026; do not rerun or overwrite:

```powershell
python -u -m scripts.train_online --parent checkpoints/demonstrations/attempt_1.pt --output-dir checkpoints/online/attempt_3 --device cuda
```

Policy and target weights are preserved; Adam and the 10,000-transition online
replay start fresh. The fixed protocol uses 2,000 alternating-color episodes,
150 learner decisions, batch 32, warm-up 1,000, learning rate 0.0001, gamma 0.99,
existing PER and one update per learner decision after warm-up. Epsilon starts
at 0.30, multiplies by 0.998 once per episode containing updates, and floors at
0.05. Target synchronization is every 10 episodes; training seed is 67890.
`bootstrap_truncation=True` retains legal next actions at artificial limits while
preserving the existing -0.1 truncation penalty and all other rewards.

The output directory must not exist. Progress is printed and appended to
`progress.jsonl` every 25 episodes. Full checkpoints (including online replay,
Adam, epsilon, RNG, parent provenance and holdout manifest) are saved every 100
episodes, including episode 2,000. Evaluation JSON files and checkpoint metadata
retain the loaded baseline and episodes 1,000 and 2,000: seeds 54321/98765,
50 greedy games per color per seed, 150 decisions. Evaluation preserves training
RNG, epsilon and model mode, uses separate replay, and performs no optimization.
Checkpoints are saved before evaluation and updated with its results afterward.
No best-checkpoint selection, early stopping, tuning or automatic resume is added.
Final success requires at least 70 outright wins in each primary block.

Attempt 3 completed 2,000 episodes and its scheduled baseline/1,000/2,000
evaluations. Final primary wins were 11/100 and 13/100. The separate seed-20261206
behavior/held-out tactical follow-up was not executed; subsequent 04/04B/04C
evaluations provide different evidence, not that missing diagnostic. Preserve all
original artifacts. See TRAINING_STATUS.md for the completed measurements.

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
