# ARCHITECTURE

This document describes the architecture implemented in the current working repository.

## Repository layout

- `src/chess_rl/env/` — chess environment.
- `src/chess_rl/utils/` — board/action encoding, legal-action selection/masking and replay memory.
- `src/chess_rl/models/` — original fixed-output CNN, State-Action network and experimental spatial variant.
- `src/chess_rl/agents/` — `RandomAgent`, `DQNAgent` and `StateActionDQNAgent`.
- `src/chess_rl/training/` — episode execution, training orchestration, self-play, summaries, checkpoints and diagnostics.
- `scripts/` — standalone utility script(s).
- `tests/` — automated test suite.

## Chess environment

`ChessEnv` owns a `python-chess` board, exposes legal moves, applies `chess.Move` objects and returns independent board copies. Environment reward is deliberately canonical and color-neutral for the training layer: White win `+1`, Black win `-1`, draw or unfinished game `0`.

The environment uses `board.is_game_over()` without automatically claiming threefold repetition or the fifty-move rule. Artificial training truncation is handled above the environment.

## State representation

`encode_board()` returns a float tensor of shape `(18, 8, 8)`.

- channels 0–5: White pawn, knight, bishop, rook, queen, king;
- channels 6–11: Black pawn, knight, bishop, rook, queen, king;
- channel 12: White kingside castling right;
- channel 13: White queenside castling right;
- channel 14: Black kingside castling right;
- channel 15: Black queenside castling right;
- channel 16: en-passant target square;
- channel 17: side to move, all ones for White and zeros for Black.

The representation is absolute. It is not rotated or recolored when the learner plays Black.

## Action representation

The external action space contains 4272 integer actions.

- 0–4095: `from_square * 64 + to_square` for non-promotion moves.
- 4096–4271: explicit promotion actions for every legal promotion origin/destination geometry and each of queen, rook, bishop and knight.

`decode_action_components()` maps an action ID to `(from_square, to_square, promotion_type)` for the State-Action model. Existing replay transitions therefore use the same action IDs for both model families.

## Original fixed-output DQN

`DQNCNN` implements:

`18×8×8 state → Conv(32) → Conv(64) → Flatten → Linear(512) → 4272 Q-values`

The final layer has no bias. `DQNAgent` owns independent policy and target networks, an Adam optimizer and epsilon-greedy exploration state.

Greedy selection computes the full action vector and restricts the choice to legal encoded actions. Exploration samples only legal moves.

This is the model family used by the current `main()` frozen-opponent self-play workflow.

## Experimental State-Action DQN

`StateActionDQN` replaces the dedicated 4272-output head with an explicit state-action function.

State path:

`18×8×8 → Conv(32) → Conv(64) → Flatten → Linear(256)`

Action path:

- from-square embedding: 16 dimensions;
- to-square embedding: 16 dimensions;
- promotion embedding: 4 dimensions.

The resulting 36 action features are concatenated with the 256 state features. The shared Q-head is:

`292 → 256 → 1`

The network supports:

- scoring multiple legal actions after encoding one state once;
- batched scoring of one selected action per state;
- batched maximum legal-action evaluation for non-terminal next states.

`StateActionDQNAgent` mirrors the policy/target, epsilon-greedy, optimizer, Bellman-update and serialization interfaces needed by the existing RandomAgent training path. Terminal next states receive future value zero and are excluded from next-state legal-action evaluation.

### Experimental spatial State-Action variant

`SpatialStateActionDQN` extends `StateActionDQN`. For each selected action,
`destination_square_features()` extracts the 18 encoded board channels at its
destination square and concatenates them with the 256 state features and 36
action features. Its Q-head therefore receives 310 inputs instead of 292.
This supplies an action-conditioned spatial lookup, not new chess information
or a prescribed move value.

The variant implements `evaluate_state_action_pairs()`,
`evaluate_action_ids()` and its own `evaluate_legal_action_maxes()`.
`StateActionDQNAgent(spatial=True)` instantiates matching spatial policy and
target networks, and tests cover non-terminal Bellman updates and target
synchronization. The variant can be trained against `RandomAgent` using the
existing State-Action training path. It remains separate from the original
`DQNCNN` self-play workflow used by `main()`.

`StateActionDQNAgent` accepts `device="cpu"` (default) or `device="cuda"`, checks CUDA availability, and places its networks and training tensors on the selected device. `scripts/run_state_action_probe.py` exposes `--device` and synchronizes CUDA for accurate training-phase timing. This support is specific to the experimental State-Action path.

The State-Action architecture is not used by `main()` and is not integrated into the current frozen-opponent self-play helper, whose opponent type is `DQNCNN`.

## Replay and learning

`ReplayBuffer` stores `Transition` objects containing state, action, reward, next state, terminal flag and legal next actions. It also stores one priority per transition.

The main learning path uses Prioritized Experience Replay:

- `alpha = 0.6`;
- `beta = 0.4`;
- priority epsilon `1e-6`;
- new transitions start at the current maximum priority;
- prioritized sampling is with replacement;
- importance-sampling weights are normalized by their maximum;
- priorities are updated from absolute TD errors plus the epsilon.

Uniform `sample()` remains available but is not the main training sampler.

## Episode and reward semantics

`episodes.py` separates low-level environment interaction from complete learner-vs-opponent episodes.

A learner transition in DQN-vs-opponent play spans the learner move and, when the game continues, the opponent response. Rewards stored for learning are from the learner's color perspective.

Learning reward can contain:

1. canonical terminal chess reward converted to learner perspective;
2. material shaping: `0.01 * change in learner-perspective material balance` across the complete learner transition;
3. `STEP_PENALTY = -0.0005` on ordinary non-terminal, non-truncated learner transitions;
4. `TRUNCATION_PENALTY = -0.1` on the final artificially truncated transition.

Artificial truncations support optional Bellman bootstrapping through
`bootstrap_truncation`:

- `False` (default): the final transition has `done=True` and no
  legal next actions.
- `True`: the final transition has `done=False` and retains legal
  next actions for the Bellman target.

Real chess endings remain terminal in both cases. The truncation
penalty is unchanged. Greedy evaluation still reports truncations
separately from wins, draws and losses.

Diagnostic-game recording accepts the same option so its TD analysis
can follow the training semantics.

## Training orchestration

`train_dqn.py` provides:

- multi-episode training against `RandomAgent`;
- alternating learner colors;
- target synchronization;
- progress callbacks;
- checkpoint/evaluation scheduling;
- balanced White/Black RandomAgent evaluation;
- normalized evaluation scoring;
- training summaries;
- greedy diagnostic PGN generation;
- the executable `main()` workflow.

`TrainingSummary` and `EvaluationSummary` live in `results.py` so aggregate metrics are represented explicitly rather than recalculated ad hoc by callers.

The training and evaluation summaries also preserve truncation diagnostics.
These include claimable-threefold and claimable-fifty-move counts, truncations
without either claimable draw, and aggregate final-material statistics for
truncated games: total remaining material, learner material balance and
absolute material balance.

## Frozen-opponent self-play

`self_play.py` creates an independent frozen `DQNCNN` copied from the original agent's policy network. Its parameters do not require gradients and it selects greedily.

The frozen opponent and Bellman target network are distinct:

- target network: stabilizes Bellman targets;
- frozen opponent: stabilizes experience generation against a changing learner.

`train_against_frozen()` can alternate learner color and independently schedule target synchronization, frozen-opponent refresh, checkpoints and evaluation callbacks.

## Evaluation and model selection

RandomAgent remains the provisional stable benchmark. Evaluation sets epsilon to zero temporarily, does not train the agent and uses a separate temporary replay buffer.

Balanced evaluation combines equal numbers of White and Black games. The score is:

`(wins + 0.5 * draws) / episodes`

Losses and truncations contribute zero points.

`main()` uses this score to retain `checkpoints/best.pt` when a strictly better score is observed.

## Persistence

Both DQN agent classes expose compatible `state_dict()` / `load_state_dict()` structures containing policy network, target network, optimizer and epsilon.

`ReplayBuffer.state_dict()` stores capacity, transitions and priorities and can load older replay states without priorities by assigning default priority `1.0`.

`checkpoint.py` composes agent state and replay-buffer state into a training checkpoint and optionally stores metadata. 

Training checkpoints also persist Python, NumPy, PyTorch CPU and, when available, CUDA RNG states. RNG restoration is optional in the shared checkpoint loader.

The experimental State-Action probe uses this infrastructure to support explicit checkpoint resume. Probe checkpoint metadata includes the cumulative completed-episode count, architecture, training configuration and terminal-transition labels aligned with replay-buffer order.

On resume, the probe validates checkpoint metadata, restores the agent and replay buffer, reconstructs terminal labels and preserves the restored training RNG state across the initial evaluation. It then resumes training using the saved cumulative episode count. Subsequent checkpoints are written to the original run directory.

The implementation supports practical training continuation. Exact numerical equivalence between an uninterrupted run and a split resumed run remains unverified.

## Experimental mate diagnostics

The repository provides separate diagnostic utilities for the spatial State-Action DQN.

- `scripts/inject_mate_replay.py` constructs verified mate-in-one replay transitions from CSV positions.
- `scripts/diagnose_mate_generalization.py` extracts and associates mate positions from seeded data and recorded games.
- `scripts/diagnose_mate_q.py` evaluates mate-action and non-mating-alternative Q estimates. Its Bellman enrichment uses uniform RandomAgent replies and the target network, without artificial truncation.
- `scripts/diagnose_mate_replay.py` matches generated mate transitions against stored replay content and summarizes replay Q, Bellman targets and TD errors by outcome category.
- `scripts/run_state_action_probe.py` provides the reusable `calculate_replay_learning_signal()` helper for replay-level learning-signal calculations.

The Bellman enrichment exposes:

- `alternative_expected_reward`: expected immediate reward across opponent replies.
- `alternative_expected_bootstrap`: expected discounted target-network continuation value.
- `alternative_expected_target`: their sum, preserving the existing target semantics.

Terminal replies have zero bootstrap.

The replay matcher compares complete encoded transition content. Matching does not establish historical provenance or sampling frequency.

The diagnostic utilities distinguish stored-action Q estimates from maximum mating-action Q estimates and do not treat target-network predictions as observed returns.

These tools do not modify the training algorithm, reward function or replay-sampling policy.

## Reusable transition reward (implemented)

`transition_reward()` in [episodes.py](src/chess_rl/training/episodes.py) composes
White-perspective environment reward converted to the player, material shaping
across the complete transition, and the existing truncation-or-step penalty.
The episode loop calls it. `done` means board termination, not a truncation-derived
Bellman flag. The extraction changes neither numerical semantics nor the agent,
network, optimizer, replay layout or encoders.

The KQK probe also implements `--global-ranking`: one legal-action Q vector per
reserved position, best mate/non-mate comparison and board-outcome classification.
It is evaluation-only; the completed run is recorded in TRAINING_STATUS.md.

## Demonstration ingestion (implemented)

[demonstrations.py](src/chess_rl/training/demonstrations.py) defines
`DemonstrationTransition`, `DemonstrationGame`, `RejectedGame`,
`iter_pgn_demonstrations(stream, *, source)` and the shared
`make_demonstration_transition(previous, following, move, reward, done, starting_ply)`.
[puzzle_demonstrations.py](src/chess_rl/training/puzzle_demonstrations.py) defines
`DemonstrationPuzzle`, `RejectedPuzzle` and `iter_lichess_puzzles(stream, *, source)`.
Neither iterator inserts into replay or trains a model. Callers own the text stream
and encoding; CSV streams should be opened with `newline=""`.

### Shared transition contract

`DemonstrationTransition` wraps the unchanged replay `Transition`, adding original
current `legal_actions`, `player_color` and zero-based `starting_ply`. Next legal
IDs remain in `Transition.next_legal_actions`; terminal transitions have none.
All legal alternatives are preserved. No negative labels are created, and a
recorded solution is not assumed to be the only correct action.

The shared constructor uses existing board/action encoders and `transition_reward()`.
Callers validate the trajectory and supply board-derived environment outcomes.
A same-player interval includes the demonstrated move and recorded opponent reply,
unless the board terminates first. Rewards convert the White-perspective environment
outcome to the acting player, add material change over the complete interval scaled
by 0.01, and apply the existing -0.0005 step penalty only when nonterminal. Terminal
material shaping remains active. No artificial horizon or truncation reward is
introduced. Claimable threefold/fifty-move draws remain nonterminal; automatic
fivefold/seventy-five-move endings retain the environment's existing semantics.

### Human games

The PGN iterator yields one accepted game or rejection at a time, buffering one
complete game plus at most a lookahead header line. Python-chess is the primary
parser; limited coverage, result and framing checks prevent silent truncation or
ignored corrupt text. This is not a comprehensive PGN grammar validator.
Standard initial-position games are supported; custom starts, Chess960 and other
variants are rejected. Both colors contribute transitions, with starting plies
counted from the game's initial position.

The entire game is validated before records are returned. Malformed, unfinished,
illegal-move or inconsistent-result games are rejected atomically. A live ChessEnv
retains move history during replay; stack-free snapshots are used only for encoding
and material comparisons. This preserves automatic repetition termination.

Completed resignations, timeouts and agreed draws on nonterminal boards are accepted.
Complete two-ply intervals retain `done=False`; the final incomplete interval is
omitted. The reported result never manufactures a terminal reward. Actual board
termination requires agreement with the reported result and disables bootstrapping.
Even a completed game with no complete interval can be accepted with no demonstrations.

`DemonstrationGame` preserves copied parsed PGN headers, caller-supplied `source`,
one-based `game_ordinal`, `reported_result`, actual `board_result` and
`board_termination` (None when nonterminal). `game_id` is SHA-256 of the versioned
standard-mainline content: initial FEN and ordered UCI moves. It excludes headers,
reported result, annotations, file name and ordinal, so unrelated metadata edits
and repeated exports retain the same identity.

`RejectedGame` contains source, game ordinal and reason. Iteration continues at a
safe game boundary. Unclosed annotations or otherwise ambiguous framing raise a
contextual ValueError instead of guessing a boundary. I/O and decoding failures
propagate without partial emission.

### Tactical puzzles

The CSV iterator uses the standard CSV reader, one logical row at a time. Required
columns are `PuzzleId`, `FEN`, `Moves` and `Themes`; extra columns are retained.
Rows outside `mateIn1`, `mateIn2` and `mateIn3` are skipped. Selected rows with
conflicting mate-length labels are rejected. Missing, empty or whitespace-only
`Rating` becomes None; a nonempty rating must be a nonnegative integer.

A complete six-field FEN must describe a valid, nonterminal standard board. It is
assigned to a fresh ChessEnv with `done=False`; python-chess and ChessEnv determine
legality and actual outcomes. The first UCI move is the opponent's setup move and
contributes neither a demonstration nor reward to the solver's first interval.
Only the solving player contributes records, for either color. Starting plies are
relative to the supplied FEN: setup=0, solver decisions=1,3,5.

For `mateInN`, the recorded line must contain exactly 2*N plies including setup.
Every move must be legal, with no continuation after termination, and the final
board must be actual checkmate delivered by the solver. Incomplete lines, draws,
illegal moves and inconsistent lengths reject the entire puzzle before any records
are returned. Ending the recorded line never creates terminality by itself.

`DemonstrationPuzzle` preserves `puzzle_id`, source, one-based data `row_ordinal`
(including skipped/rejected rows), solver color, mate length, optional parsed rating,
themes, all copied original CSV metadata, and actual board result/termination.
Future splitting should group by ("lichess", puzzle_id), independent of export file,
row order or rating. Human and tactical records have distinct container types and
remain separate from ordinary online experience.

`RejectedPuzzle` contains source, row ordinal, available puzzle ID and reason.
Invalid rows can be rejected and iteration continued when CSV framing is intact.
Missing/duplicate required schema information and ambiguous CSV syntax stop with
contextual ValueError; I/O and decoding failures propagate. No partial puzzle is
emitted, and no parser recovery is attempted across uncertain CSV boundaries.

### Limits and next increment

FEN does not contain pre-puzzle repetition history. History from the supplied FEN
onward and its move counters are retained, but earlier repetitions cannot be
reconstructed. A valid FEN is not a proof of historical reachability. Recorded
mate length and final checkmate are checked; there is no search to prove shortest
or forced mate, enumerate every correct action, or establish human move optimality.

Milestone 4.1 implements the mathematical demonstration preference loss below;
milestone 4.2 implements separate accepted-action preparation. Milestone 4.3,
combination with existing TD learning, is implemented below.
Protection from ranking pressure applies only to the accepted set; undiscovered
valid alternatives may receive ranking pressure intentionally. The local runner below
now supplies bounded preparation, whole-item splitting/deduplication and sampling.
Dataset persistence and mixed replay remain deferred. The first pretraining
experiment is recorded in TRAINING_STATUS.md.
Stable identities enable whole-game/puzzle splits; they do not
prevent shared openings, transpositions or duplicate positions crossing splits.
Tablebase demonstrations remain a possible later source. Agents, networks, encoders,
environment, replay storage and checkpoint formats are unchanged by ingestion.

## Standalone demonstration preference loss (milestone 4.1)

[demonstration_loss.py](src/chess_rl/training/demonstration_loss.py) exposes
`demonstration_preference_loss(q_values, accepted_mask, margin)`. It accepts a
nonempty dense one-dimensional finite floating tensor of legal-action Q-values,
an aligned boolean mask on the same device with at least one accepted action,
and a positive finite real scalar margin (not a tensor or boolean). Margin must
also remain positive and finite when represented in the Q dtype.

The generalized multi-positive objective is
`max(Q + margin * non_accepted_mask) - max(Q_accepted)`.
The implementation uses the equivalent `relu(max(Q_non_accepted) -
max(Q_accepted) + margin)` and returns a connected zero if every action is accepted.
The scalar preserves Q dtype, device and autograd. Satisfied constraints, including
the exact margin boundary, have zero gradients. Under violation, maxima within
each set share gradients equally when tied. Only the best accepted value competes;
accepted actions are not required to have equal Q-values. The function neither
moves input tensors nor detaches gradients, and explicitly rejects malformed input.
Arithmetic retains the input precision and its ordinary floating-point limits.

Accepted-action policy (D-032; preparation implemented in milestone 4.2):

- Human demonstrations accept only the recorded move.
- Tactical demonstrations accept the recorded move and every legal immediate
  checkmate, identified by direct legal-move enumeration and python-chess checks.
- No minimax, alpha-beta pruning, recursive forced-mate verification, Stockfish,
  engine evaluation or multi-ply chess search will be introduced. No future
  opponent responses are explored to identify accepted actions.
- Other legal actions are non-accepted, not objectively incorrect. Alternative
  multi-ply mating sequences are neither discovered nor verified and may receive
  ranking pressure. This incomplete supervision is an intentional limitation.

Chess-specific accepted-action identification remains separate from this purely
mathematical function. No puzzle adapter, new transition, TD integration, optimizer
update or demonstration-assisted training is supplied by milestone 4.1.

## Accepted-action preparation (milestone 4.2)

[demonstration_actions.py](src/chess_rl/training/demonstration_actions.py) exposes
`prepare_accepted_actions(demonstration: DemonstrationGame | DemonstrationPuzzle)
-> tuple[tuple[int, ...], ...]`. Result i belongs to `demonstration.demonstrations[i]`;
accepted IDs follow the original legal-action order. Future sampling must preserve
this positional association and retain the original container's identity/provenance.
Preparation is independent of network parameters and intended before repeated
optimization updates. No masks, batching, sampling, caching or persistence are added.

Human records accept only their recorded action, including when another move mates.
Tactical records accept the recorded action plus every legal immediate checkmate,
even when another move mates sooner. Non-accepted actions have unknown quality;
undiscovered multi-ply solutions may receive ranking pressure intentionally.

Tactical positions are reconstructed from preserved FEN/Moves through ChessEnv.step,
retaining available history. At solver plies, bounded validation checks record count,
ply, player, action, complete legal-action set and encoded current state. Duplicate
IDs are rejected; reordered legal tuples are accepted and their order preserved.
Candidate moves are pushed, checked for immediate checkmate and popped in a finally
block. No alternative opponent responses or multi-ply solutions are explored.
Final recorded solver checkmate and stored board outcome must agree before return.

Stored and reconstructed state tensors must be on the same device, with no implicit
transfers. Ordinary ingestion outputs are CPU tensors under normal PyTorch default-
device configuration; this is not a CPU-only restriction. No dtype validation is added.

Results return atomically, with contextual ValueError for inconsistent inputs and
TypeError for unsupported container types. Original records, metadata and tensors
are not mutated. Human validation checks legal-ID structure and recorded membership;
it does not reconstruct human games. Tactical validation protects label alignment,
not full object integrity: rewards, next states and historical provenance are not
revalidated. Input objects must remain stable during preparation and their association
must remain valid afterward. ChessEnv's incidental reward/snapshot calculation is
retained for consistent termination semantics; transition rewards are not recomposed.

Pre-FEN history remains unavailable. There is no shortest/forced-mate proof, engine
or search. Ingestion records, encoders, agents, networks, replay and checkpoint formats
are unchanged by preparation. TD integration is implemented in milestone 4.3 below;
experimental results are recorded separately in TRAINING_STATUS.md.

## Combined demonstration and TD update (milestone 4.3)

[StateActionDQNAgent](src/chess_rl/agents/state_action_dqn_agent.py) exposes:

```python
train_demonstration_step(
    batch: Sequence[tuple[DemonstrationTransition, tuple[int, ...]]],
    *, margin: float, preference_weight: float,
) -> DemonstrationUpdateResult
```

Each pair associates an original record with its prepared accepted IDs. Prepare
acceptance once before repeated updates. The caller retains parent identity and
provenance and preserves association through sampling. This method does not replay
chess, verify the acceptance policy, recompute rewards or generate transitions.

Both human and tactical recorded actions contribute to
`mean(squared TD error) + preference_weight * mean(per-record preference loss)`.
Each record has equal weight regardless of its legal-action count. Public
`evaluate_action_ids()` (including the spatial override) scores actions in stored
order with gradients. An aligned boolean mask selects accepted actions; the recorded
Q-value is indexed from that same vector. Alternative accepted actions receive no
fabricated TD supervision. D-032's incomplete acceptance policy remains unchanged.

The private `_td_loss()` is shared with ordinary `train_step()`. It retains
`reward + gamma * max_legal Q_target(next_state)` with zero terminal bootstrap,
target inference under no-grad, and existing optional importance weighting before
mean reduction. No Bellman, reward, draw, PER or priority semantics change.
There is exactly one combined backward pass and optimizer step on success.
`DemonstrationUpdateResult` in [results.py](src/chess_rl/training/results.py) returns
detached pre-update total, TD and unweighted preference losses and absolute
recorded-action TD errors in batch order. Epsilon, target synchronization, replay
insertion/priorities, sampling and checkpoint scheduling remain caller-owned.

### Input and numerical contracts

- Nonempty sequence of `(DemonstrationTransition, tuple of accepted IDs)` pairs;
  unique, in-range current/next legal IDs and accepted IDs; accepted IDs are a
  subset of stored legal IDs and include the recorded action. Terminal next-action
  lists are empty; nonterminal ones are nonempty. Rewards are finite real values.
- Dense finite float32 observations have shape `(BOARD_CHANNELS, 8, 8)`, reside on
  CPU or CUDA, and have `requires_grad=False`. They are rejected, not detached,
  if trainable. All nonterminal next states must share one device before stacking;
  current states transfer individually and the next-state batch transfers explicitly
  to the agent device. Terminal next-state devices do not participate in stacking.
  Device mismatch and observation validation occur before policy scoring.
- Margin and preference weight are explicit real scalars, excluding bool/tensors.
  Margin is positive and finite, including in the Q dtype. Weight is nonnegative
  and finite; exact zero supports TD-only control. Positive weights that become
  zero or nonfinite in the effective loss dtype are rejected. Extreme hyperparameter
  conversion overflow is reported as ValueError; no experimental upper bound is set.
- Pre-backward rejection preserves parameters, optimizer state and existing
  gradients. A nonfinite total loss is rejected before clearing gradients.
  After backward, parameter-gradient finiteness is reduced on device before a host
  decision. Nonfinite gradients are cleared and optimizer.step is skipped; model
  parameters and optimizer state are preserved, but previous gradients are not
  restored. No clipping, snapshots, rollback or transaction is implemented.

Finite loss does not guarantee finite gradients, and finite gradients do not
guarantee finite Adam moments or safe extreme updates. Ordinary TD numerical behavior
is unchanged. Validation protects structural/numerical association, not chess truth
or complete provenance; inputs must remain stable during the call.

### Verification and remaining limitations

Final approved implementation: 106 focused, 542 related regression and **903 total
tests passed**, including conditional CUDA cases. Tests cover initialized Adam
rejection, finite-forward/nonfinite-backward behavior, scalar representability,
nonterminal human endings, active alternative accepted actions and real encoded
boards for zero-weight parameter/optimizer equivalence. The latter test locally
disables cuDNN TF32 convolution to compare at the original tolerances; production
precision settings are unchanged and bitwise equivalence is not promised.

Spatial scoring repeats board encoding per legal action. Per-record validation
and scalar reporting cause CUDA synchronization. Neither cost has been benchmarked
for this demonstration workflow or optimized in this milestone.
Opponent-reply distribution mismatch, offline bootstrap overestimation, competing
preference/return scales, lack of TD targets for alternative accepted mates, incomplete
supervision, and observation aliasing remain experimental risks. These are deferred,
not prerequisites for further safeguards or architecture work.

The immediate priority is consistently defeating RandomAgent through bounded
training and full-game evaluation. No demonstration runner, dataset preparation,
mixed replay or experimental demonstration training has been implemented by 4.3.
The next proposal reuses this API and existing evaluation/checkpoint helpers in a
small script, now implemented below. Historical attempt limits are superseded by D-034.

## Local demonstration runner (post-0.9.5, approved)

Online continuation is now orchestrated separately by
[scripts/train_online.py](scripts/train_online.py), using the existing
`train_against_random()` loop. It transfers policy/target weights only, starts
fresh Adam and online replay, and stores parent metadata plus online configuration
and counters. Primary evaluations preserve all training RNG states and reuse the
existing isolated greedy evaluator. The approved protocol uses truncation
bootstrapping without modifying rewards. See README for the fixed settings and
the separate reuse of the retained final behavior/tactical diagnostic. This is
a completed runner and experiment; see TRAINING_STATUS.md. New runs still require authorization.

[scripts/train_demonstrations.py](scripts/train_demonstrations.py) implements that
approved script without modifying learning, ingestion, replay or checkpoint APIs.
`prepare_data()` reads bounded local sources and retains ordinary lists of
`(parent, original_record, accepted_ids)` triples. Whole-item deduplication and a
seeded identity-hash split precede flattening; acceptance is prepared once per
selected training item. Held-out items retain identity/split evidence but are not
sampled or retained as tensor datasets. Shared positions and human/puzzle source-game
overlap are not detected. File-order selection is not representative random sampling.

`sample_batch()` chooses a source by the explicit human probability, then a uniform
record with replacement, using a private seeded RNG. Parent identity and acceptance
remain associated; no replay adapter is used. Longer games have more weight within
the human pool. Existing combined updates and target synchronization are called at
explicit update counts, with throughput measured separately from preparation/evaluation.

Initial/final evaluation reuses `evaluate_against_random_both_colors()` with two
distinct seed blocks, restoring Python RNG and model mode afterward. The same seeds
are used before/after, but changed policies can produce different opponent trajectories.
No cross-device bitwise reproducibility is promised. Checkpoints use existing helpers
and an empty replay buffer; metadata contains settings, selected identities/splits,
counts, timing and evaluations. A save precedes final evaluation so model output
survives an evaluation failure; final metrics are saved afterward. There is no resume,
automatic tuning, processed-dataset format or online training in this script.

Record caps bound retained data per source, including held-out items, without cutting
items. Input scanning and temporary importer memory are not bounded by those caps.
No chess quality filter or mate-length balancing is added; preparation reports the
selected composition. These limits and the existing numerical/RL risks remain visible
when reviewing experiments. Attempt 1 used this architecture unchanged; measured
results and throughput are recorded in TRAINING_STATUS.md, not architectural claims.

## Standalone evaluation controls (0.10.0)

`scripts/evaluate_mate_override.py` composes existing greedy selection, ChessEnv,
RandomAgent and exact immediate terminal detection. Historical defaults are unchanged;
`--paired` selects 04B and `--controls <04B directory>` selects 04C. No production
network, agent, reward, replay, checkpoint format or learning algorithm is modified.
Only saved policy/target weights are loaded for inference; stored Adam/replay/RNG
are not restored. Evaluation preserves RNG/modes/epsilon and checks network state;
optimizer pre-hooks reject updates. Checkpoint hashes are checked before/after.

Each paired game resets/restores Python, NumPy and Torch CPU/CUDA RNGs. The neural
epsilon-zero selection still consumes one Python random draw per decision. 04C
rule controls mirror that opponent-stream draw while using a domain-separated
private stream for RandomAgent choice or highest-value capture ties/fallback.
Immediate-mate override always uses the first mating move in original legal order.
The A/B random-control trajectories are checked exactly up to the first override;
other cross-policy comparisons only share the seed manifest, not trajectories.
Rule controls run on CPU; neural policies on the recorded device. One seed-42 fresh
reference follows the old initialization recipe without claiming a certified saved
initial policy. JSONL progress, compact summaries and representative PGNs remain
outside production learning. Compact release evidence is under experiments/.
