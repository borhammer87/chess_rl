# Historical status and roadmap before 04C consolidation

This snapshot preserves earlier evidence and planned work. Its current/next-step
statements are historical, NOT active instructions. See ../../CURRENT_STATE.md.


# Original CURRENT_STATE.md

# CURRENT STATE

## Active milestone - 6 December 2026

The open-ended diagnostic cycle is closed as a development priority, not as a
claim that its causal questions are solved. The active direction is
**demonstration-assisted DQN**, retaining Spatial State-Action DQN, encoders and
existing reward semantics. Milestone 4.1, the standalone mathematical demonstration
preference loss, and milestone 4.2, accepted-action preparation, are complete.
Milestone 4.3, integration with existing TD learning, is complete and independently
approved. Version 0.9.5 was committed locally as `f587175` and tagged `v0.9.5`;
the release verification reran the full suite with 903 passing tests. Nothing was pushed.

The immediate priority is **consistently defeating RandomAgent**. Playing strength,
not infrastructure completeness or test count, is the primary progress measure.
The approved small local-PGN/CSV runner is implemented in
`scripts/train_demonstrations.py`, with focused orchestration tests, and is approved.
It prepares a bounded dataset, trains the existing spatial agent, saves it and reuses
RandomAgent evaluation. README.md documents preparation-only and the executed run command.
No additional robustness work, architecture optimization or mixed replay is needed
before this first controlled training path. Attempt 1 completed 5,000 CUDA updates
on 6 December 2026. Final wins were 10/100 and 9/100 versus initial 1/100 in each
seed block, below the required 70/100 in both. Attempt 2 also completed 5,000 updates
from fresh seed-42 initialization, changing only preference_weight from 0.1 to 1.0.
Final wins were 15/100 and 10/100, again below target. One of three attempts remains;
no further run is authorized. The runner remains separate from the 0.9.5 release commit.
Full measurements, color breakdown and retained evidence are in TRAINING_STATUS.md.

Attempt 1 evaluation-only behavior audit (seed 20261206): 12 wins, 0 losses, 61 draws,
27 truncations. Draws: 57 automatic fivefold repetitions, 3 stalemates, 1 insufficient
material. Mean final material was +18.13 in draws and +10.00 in truncations; only
12/266 encountered immediate-mate opportunities were converted. Existing held-out
puzzles (295 items / 480 solver records) show improved but limited position selection:
trained mateIn1 first-action mate accuracy 43/151 versus initial 7/151. These are not
complete puzzle-solving rates. Ten annotated PGNs and full evidence are linked in
TRAINING_STATUS.md. No optimization occurred; checkpoint and datasets are unchanged.
Attempt 2 repeated the same diagnostic: 8 wins, 2 losses, 80 draws and 10 truncations.
Draws were 70 fivefold repetitions and 10 stalemates. Mean final material increased
from +16.11 to +22.10, but game mate selection fell from 12/266 to 8/345. Held-out
mateIn1 first-position mate selection increased from 43/151 to 54/151. Identical
held-out identities and initial-model selections were verified. Optimization took
821.49 s (6.086 updates/s); an unexplained 164.83 s reporting interval limits runtime
comparison. Full evidence and limitations are in TRAINING_STATUS.md.
The online continuation implementation is now approved and provided by
`scripts/train_online.py`: preserve attempt-1 policy/target, fresh Adam/replay,
2,000 alternating-color episodes, epsilon 0.30 -> 0.05 with 0.998 episode decay,
and `bootstrap_truncation=True` without changing the truncation reward. See README
for the complete fixed protocol. Baseline/1,000/2,000 primary evaluations isolate
training state; final behavior/tactical comparison reuses the existing one-off
diagnostic separately. Next: review implementation and explicitly approve training.
No real-data optimization has run; the third and final attempt remains available.
Verification: 8 focused tests, 196 related tests and 930 full-suite tests passed,
including CPU/CUDA initialization and evaluation isolation. Actual attempt-1 CUDA
weight loading was checked without optimization; both demonstration checkpoint
hashes still match the recorded evidence. Existing full-suite tests wrote the
legacy `checkpoints/evaluation_game.pgn`; its prior contents were not snapshotted,
so preservation of that file cannot be certified. No attempt-3 directory exists.

Initial dataset preparation - 6 December 2026:

- Files outside Git: `data/local/human.pgn` and `puzzles.csv`.
  `selection_report.json` alongside them records source URLs, original ordinals,
  identities, selection counts and SHA-256 hashes; preparation logs/metrics are retained.
- January 2013 official standard Lichess archive: 300 games, both ratings >=1600;
  289 rapid and 11 classical by base seconds + 40 increments. Player-game ratings:
  min 1600, median 1723.5, mean 1742.33, max 2025. Historical ratings are not a
  guarantee of move quality or comparable current playing strength.
- Official puzzle export: exactly 1500 mateIn1, 1000 mateIn2 and 500 mateIn3.
- Selection rejected three human candidates for moves after board termination;
  no selected puzzle candidates were rejected and no selected identities duplicated.
  Filtered-file ingestion/preparation reported zero rejects and duplicates.
- Seed 42, holdout 0.1: human 19,868 training / 1,585 held-out records;
  puzzles 4,520 training / 480 held-out records. No item was cut by the 30,000
  per-source record cap. Selection follows source order, not a representative sample.
- Existing `--updates 0` command succeeded: 8.91 s preparation (11.05 s including
  process startup), approximately 846 MiB peak working set and 1.71 GiB peak
  committed memory. No model, optimization, evaluation or checkpoint was created.
- Raw selected files total 809,317 bytes. Streaming decompression retained only
  the subsets, not the complete compressed or expanded archives. Both SHA-256
  hashes matched the selection manifest before and after attempt 1.

Runner verification: **19 focused**, **524 related regression** and **922 full-suite
tests passed**, including CPU/CUDA synthetic update and checkpoint round trips.
CLI help and staged, unstaged and new-file whitespace checks passed. Synthetic
fixtures exercise orchestration; they are not experimental playing-strength results.

Implemented: global legal-action ranking diagnostic, reusable `transition_reward()`,
human PGN ingestion and Lichess `mateIn1`/`mateIn2`/`mateIn3` puzzle ingestion.
Both importers share demonstration transition construction, preserve all legal
actions without negative labels, and keep provenance outside ordinary replay.
Milestone 4.1 adds the standalone multi-positive margin loss with explicit input
validation and zero gradients for satisfied constraints, including the boundary.
Validation on 30 November: **63 focused loss tests passed** and **746 full-suite
tests passed**, including CPU/CUDA loss coverage. Staged, unstaged and new-file
whitespace checks passed.
The ingestion baseline was 683 tests, including 74 human PGN and 58 puzzle tests.

Milestone 4.2 validation on 3 December: **70 focused accepted-action tests**,
**311 combined related regression tests**, and **816 full-suite tests passed**.
Staged, unstaged and untracked-file whitespace checks passed.
`prepare_accepted_actions()` returns accepted IDs aligned with original records
and legal-action order. Prepare before repeated optimization; future sampling must
preserve this association. See ARCHITECTURE.md for device and validation boundaries.

Milestone 4.3 final verification: **106 focused**, **542 related regression** and
**903 full-suite tests passed**, including conditional CUDA cases. Staged, unstaged
and untracked-file whitespace checks passed. These are implementation checks, not
playing-strength measurements; the 0.9.5 release repeated the full-suite verification.
`train_demonstration_step()` combines recorded-action TD and preference loss in one
update, preserving existing Bellman/reward semantics. Device, observation, scalar
and pre-/post-backward rejection contracts are documented in ARCHITECTURE.md.
Finite gradients do not guarantee safe extreme Adam updates. Spatial encoding is
repeated per legal action and validation causes synchronization; no optimization
or benchmark is added. Offline bootstrap overestimation, opponent-reply mismatch,
margin/return conflict, missing TD targets for alternative accepted mates, incomplete
supervision and observation aliasing remain experimental risks.

The runner supplies bounded preparation, whole-item deduplication/hash splits,
one-time acceptance preparation, seeded source-proportion sampling, target scheduling,
throughput reporting, checkpoint saving and initial/final balanced evaluation in two
seed blocks. It retains parent/record/acceptance association and uses an empty replay
buffer only to satisfy the existing checkpoint schema. No resume, generalized dataset
infrastructure, held-out puzzle metrics or mixed demonstration/online training is added.
Attempt 1 trained on 24,388 source-separated records, reserving 2,065 records.
Optimization took 572.83 s (8.729 updates/s, 279.3 sampled records/s); no execution
or numerical failure occurred. Final evaluation was draw-heavy: 123 draws in 200
games, with 19 wins, 3 losses and 55 truncations. This improves the measured baseline
but does not establish consistent victories or an Elo rating. Existing experimental
mate-CSV utilities remain separate from the new ingestion modules.

1. Reward composition extraction - completed (`transition_reward()`).
2. Human PGN ingestion - completed.
3. Lichess puzzle ingestion - completed.
4. Simplified DQfD-inspired demonstration learning - update-level implementation complete:
   4.1 mathematical loss, 4.2 accepted-action preparation and 4.3 TD integration.
5. Training dataset preparation - completed for the initial filtered local inputs.
6. Pretraining and evaluation - attempts 1 and 2 complete; success target unmet, joint review pending.
7. Continued reinforcement learning with demonstrations and agent-generated experiences - planned.

The new milestone has a maximum of **three controlled training attempts**;
two have run and one remains. Define budgets, evaluation protocol and success criteria
before each attempt. No automatic fourth attempt or unlimited diagnostic loop.
Define a win-rate criterion over balanced, independently seeded RandomAgent games;
draw-heavy score improvements alone do not establish consistent victories. Actual
full-game playing-strength improvement is the primary criterion; puzzle accuracy
and loss are supporting measures. Approximately **1200 Elo** is a
longer-term objective, not a measured rating or an established result.

The sections below preserve earlier functionality and evidence. Historical
next-step instructions are superseded by this active sequence. See
[DECISIONS.md](../../DECISIONS.md) D-030 for rationale and
[ARCHITECTURE.md](../../ARCHITECTURE.md) for the implemented ingestion contract and limits.

## Purpose

This document is the concise snapshot of the repository's current state.

It should answer:

- what is implemented now;
- what training path is currently active;
- what has been validated;
- what problem is currently being investigated;
- what the immediate next task is.

Detailed architecture belongs in `ARCHITECTURE.md`.

Long-lived design decisions belong in `DECISIONS.md`.

Diagnostic hypotheses and experimental evidence belong in `DIAGNOSTICS.md`.

Planned future work belongs in `ROADMAP.md`.

---

## Project status

The project contains a complete DQN chess training pipeline and an experimental
State-Action DQN path.

The current development focus is not adding basic DQN functionality.


The active development focus is demonstration-assisted learning with the existing spatial State-Action DQN; the mate-selection failures below motivate this direction.

A 50-episode CUDA training experiment initialized replay with 295 verified mate transitions generated from 199 unique positions.

The final checkpoint selected mate in:

- 29/199 seeded positions (14.57%).
- 2/89 unique positions encountered during greedy games (2.25%).

The final replay contained 7,238 transitions. Content-based matching identified 295 transitions compatible with the generated terminal mate examples.

Their mean Q was 0.950013 against a terminal target of +1.

The subsequent Bellman analysis found that non-mating alternatives frequently receive Q estimates above their expected targets. Seven alternatives ending immediately in draws received mean Q approximately 1.038 despite terminal targets of zero.

Expected immediate rewards were slightly negative on average in both evaluation datasets. Only three of 45 non-terminal alternatives with expected Bellman targets above +1 required positive immediate reward to cross that threshold.

The reward-accumulation hypothesis is therefore weakened as the primary explanation for the observed failures.

Both the controlled KQK experiment and global ranking diagnostic are complete.
Human and tactical ingestion, standalone preference loss and accepted-action
preparation and combined TD/preference updates are complete. Ordinary TD learning
is unchanged; practical demonstration training and evaluation orchestration is implemented.
Attempts 1 and 2 are complete and await joint interpretation before any further experiment.

No reward, PER or architecture modification has been approved.

See `DIAGNOSTICS.md` for the detailed evidence and `TRAINING_STATUS.md` for measured results.


---

## Implemented core pipeline

The repository currently includes:

- chess environment based on `python-chess`;
- board encoding;
- fixed external action encoding;
- legal-action masking;
- replay buffer;
- Prioritized Experience Replay;
- original CNN DQN;
- experimental State-Action DQN;
- DQN / State-Action DQN agents;
- RandomAgent;
- multi-episode training;
- replay sampling and optimization;
- target-network synchronization;
- epsilon decay after successful training updates;
- episode metrics;
- training summaries;
- greedy evaluation against RandomAgent;
- checkpoint infrastructure;
- self-play infrastructure for the original DQN path;
- atomic streaming human PGN and Lichess tactical puzzle ingestion with separate provenance;
- reproducible State-Action CPU/CUDA diagnostic probe.

See `ARCHITECTURE.md` for implementation details.

---

## State-Action DQN

The experimental State-Action architecture evaluates legal actions directly
instead of producing one Q-value for every action in the full external action
space.

It is currently exercised through:

`scripts/run_state_action_probe.py`

The probe provides a reproducible CPU/CUDA test bed for training and diagnostic
experiments. Device selection does not change the original DQNCNN `main()` workflow.

The State-Action path has not yet replaced the original DQN in the main
training/self-play workflow.

---

## Current reproducible baseline

The controlled State-Action probe uses:

- 100 training episodes;
- maximum 150 learner decisions per episode;
- batch size 32;
- minimum replay size 1000;
- target-network update frequency 10;
- baseline `gamma = 0.99`;
- baseline truncation penalty `-0.1`;
- fixed initialization, training and evaluation seeds.

The reproducible 100-episode baseline produced:

### Training

- wins: 7;
- draws: 11;
- losses: 4;
- truncated: 78;
- average plies: 278.11;
- average reward: -0.1064;
- average loss: approximately 0.00035667;
- final epsilon: approximately 0.6274;
- replay size: 10,000.

### Final greedy evaluation

Across 40 balanced games against `RandomAgent`:

- wins: 2;
- draws: 5;
- losses: 4;
- truncated: 29;
- score: 0.113.

The same score was also observed after the earlier 500-episode State-Action
probe.

Therefore longer training has not yet established improved greedy performance.

---

## Current problem

The State-Action DQN:

- trains end to end;
- updates its networks;
- produces non-zero TD errors;
- produces non-trivial legal-action Q-value distributions;
- maintains a highly diverse replay at the exact encoded-state level;

but greedy evaluation remains weak and artificial truncation remains frequent.

These observations motivated the completed diagnostic phase; development now moves to the bounded demonstration-assisted milestone.

Several simple explanations have already been weakened or rejected by
controlled measurements.

See `DIAGNOSTICS.md` for the hypothesis tree, evidence and experimental history.

---

## Current diagnostic boundary

The PER investigation measured final-replay sampling probabilities
and actual training selections, including historical transitions
subsequently evicted from replay.

A controlled 100-episode experiment compared the baseline
artificial-truncation semantics (`done=True`) with optional
bootstrapping (`bootstrap_truncation=True`).

With bootstrapping enabled:

- training outcomes: 8 wins, 13 draws, 3 losses, 76 truncated;
- final greedy evaluation: 3 wins, 3 draws, 4 losses, 30 truncated;
- final balanced greedy score: 0.113;
- final replay: 10,000 transitions, including 21 Bellman-terminal
  transitions and 54 separately labelled artificial truncations.

The baseline final greedy score was also 0.113, with 29 truncated
evaluation games. The experiment therefore did not demonstrate
improved greedy performance.

Artificial truncations can now retain legal next actions and
bootstrap future values. The default remains
`bootstrap_truncation=False`.

The final greedy diagnostic-game recording now accepts the same
option, independently of greedy evaluation scoring. Its corrected
TD measurements have not yet been collected.


## Spatial capture-learning diagnosis (October 2026)

The repository contains `SpatialStateActionDQN`, a parallel experimental
State-Action variant that explicitly supplies the destination-square board
channels to the Q-head. It also contains a paired capture-learning comparison
and a five-seed runner in `scripts/run_capture_learning_probe.py`.

The controlled task compares terminal one-step knight captures of a rook
(reward `0.05`) and pawn (`0.01`). Each seed uses 300 training positions,
100 held-out evaluation positions and 50 full-set updates per model.
Across seeds 42–46, the original State-Action model reached **50.2% ± 2.8
percentage points** final evaluation accuracy; the spatial variant reached
**99.4% ± 0.9 percentage points**, winning in all five paired runs.
The mean held-out correct-minus-incorrect Q gap was approximately `-0.00001`
(original) versus `+0.03964` (spatial); the reward difference is `0.04`.

This supports the practical value of explicit action-conditioned spatial
features for this narrow task, but does not establish better full-game chess
play or isolate feature access from the slightly larger Q-head.

The spatial model's legal-next-action maxima, matching policy/target networks
and non-terminal training have been implemented and tested. A 100-episode
full-game probe now provides an initial comparison; see `TRAINING_STATUS.md`.

**Completed workflow improvement:** `scripts/run_state_action_probe.py` supports `--architecture`, `--episodes` and `--device` (CPU/CUDA), prints the experiment configuration and profiles training time. A 10-episode CUDA run completed 350 neural updates without errors; the CPU comparison completed 377 updates. CUDA took 4.13 s total versus 9.67 s on CPU, an indicative 2.34× total-time speedup, not a strict equal-work benchmark. See `TRAINING_STATUS.md`.

**Completed checkpoint workflow improvement:**

**Completed checkpoint resume workflow (October 2026):** `scripts/run_state_action_probe.py` supports explicit `--resume`. Checkpoints are saved every 25 cumulative episodes under `checkpoints/state_action_probe/<run_id>/`. Resume restores the agent, optimizer, epsilon, replay buffer, terminal-transition labels and RNG state. The probe validates architecture and training configuration before resuming. The initial evaluation does not consume the restored training RNG sequence.

Integration tests cover checkpoint restoration, cumulative episode numbering, reuse of the original checkpoint directory, configuration validation and single-load RNG restoration.

A real CUDA resume test completed successfully: 25 initial episodes followed by 25 additional episodes, producing `episode_50.pt` in the original run directory. The resumed segment took 26.50 seconds, with final epsilon 0.8061 and replay size 6,602. Final balanced greedy evaluation scored 0.525 over 40 games (6 wins, 30 draws, 0 losses, 4 truncations). Mate-in-one accuracy remained 0/4.

**Current limitation:** practical checkpoint continuation is validated, but exact numerical equivalence between uninterrupted and resumed training has not been demonstrated.


**Mate-in-one learning milestone (October 2026):**

The spatial State-Action DQN has been trained on generated KQK
mate-in-one positions using agent-selected actions and terminal
rewards (+1 for checkmate, 0 otherwise).

With 1,000 training positions, 200 held-out positions and seed
12345, a 50-round CUDA experiment achieved:

- Training greedy accuracy: 90.4%.
- Held-out greedy accuracy: 83.5%.
- Held-out mean mate Q advantage: +0.2951.
- Total attempts: 50,000.
- Final epsilon: 0.1.

The earlier four-position experiment fitted its training examples
but did not solve its held-out position.

The larger experiment provides evidence of learning within KQK,
not general chess strength. Multi-seed validation and evaluation
on other position types remain pending.

The current mate probe does not persist a reusable trained
checkpoint.



**Historical proposed task (superseded by D-030):** validate mate-in-one learning
across independent seeds and determine whether the learned policy
generalizes beyond KQK. Then assess epsilon-decay sensitivity
and persistence of the trained mate policy before considering
integration with full-game training.


**Historical proposed validation (deferred under D-030):** run controlled multi-seed spatial-versus-standard comparisons with matching training settings and the existing RandomAgent benchmark.

## Development constraints

Before proposing a repository-specific change, follow the targeted inspection and
collaborative approval cycle in [PROJECT_RULES.md](../../PROJECT_RULES.md), sections 2-4
and 10. Inspect current local files when available; read the rules in full, current
state, roadmap, complete relevant documentation sections, and relevant source and
tests. Expand inspection whenever uncertainty or dependencies require it.

Codex proposes and implements approved increments; ChatGPT critically reviews;
the user gives final approval. Preserve existing work, report concrete evidence,
run relevant tests and the full suite for implementation increments, and do not
advance automatically. Every project Markdown file is still reviewed at significant
milestone completion. Never infer current repository facts from stale context.

Do not infer general playing strength from a single seed or replace the main
self-play model without further controlled evaluation.

## Spatial full-game probe — October 2026

With `spatial=True`, 100 episodes, 150 maximum learner steps, batch size 32,
minimum replay size 1,000, target synchronization every 10 episodes,
`bootstrap_truncation=True`, and fixed probe seeds, training completed in
340.30 seconds (CPU). Training outcomes: 11 wins, 29 draws, 4 losses,
56 truncations; final epsilon 0.6274; replay size 10,000.

Balanced greedy evaluation against `RandomAgent` (20 games per color) changed
from 0 wins / 1 draw / 11 losses / 28 truncations (score 0.0125) to
8 wins / 27 draws / 1 loss / 4 truncations (score 0.5375).
This is encouraging **within this run**, not evidence of reproducibility or
strong chess play. Repetitive move sequences remain in the diagnostic game.
The original non-spatial 100-episode baseline ended at score 0.1125, but the
spatial run also enabled truncation bootstrapping, so it is **not** a strict
one-variable architecture A/B comparison.

## Earlier diagnostic milestone — November 2026

Completed:

- Mate-in-one CSV extraction and replay initialization.
- Fresh 50-episode CUDA spatial State-Action training experiment.
- Balanced greedy evaluation and independent mate-opportunity audit.
- Seeded versus encountered mate-position Q diagnosis.
- Exact-content matching of generated mate transitions against final replay.
- Replay category Q, Bellman-target and TD-error analysis.
- Expected Bellman analysis of the best non-mating alternatives.
- Decomposition of alternative targets into expected immediate reward and discounted bootstrap.
- Validation that the enriched Bellman targets match the previous diagnostic results.

Current evidence:

- 295/295 generated mate transitions are compatible with final replay content.
- Mean stored mate-action Q: 0.950013; terminal target: +1.
- Mate-selection accuracy: 29/199 seeded and 2/89 game positions.
- Non-mating alternatives are frequently preferred over mating actions.
- Seven immediate-draw alternatives have mean Q 1.038372 despite target zero.
- Expected immediate rewards are slightly negative on average.
- Only 3/45 alternatives with expected targets above +1 require positive immediate reward to cross the threshold.

Current interpretation:

The evidence favors investigating incorrect action-value estimation and action ranking before modifying material reward shaping.

Transfer within reserved KQK families was observed, but independence from original training is unverified. Non-KQK control mate calibration deteriorated during adjustment.

Current validation:

The control implementation previously passed 527 tests; global ranking subsequently passed 539. Reward extraction was reported passing 74 specific and 551 full-suite tests. These historical counts precede the ingestion milestone's reported 683 tests. These were prior execution reports; current milestone validation is recorded above.

Immediate next task:

Review attempts 1 and 2 jointly with ChatGPT and the user before proposing any further run.
Executed settings are in README.md and measured results in TRAINING_STATUS.md;
the target remains at least 70% outright wins in each of two independently seeded
balanced blocks. Neither attempt reached it.
Human records accept
the recorded move; tactical records accept it and all immediate checkmates. Undiscovered multi-ply
solutions may receive ranking pressure; non-accepted moves have unknown quality.
No chess search, engine evaluation or forced-mate verification is permitted.
TD integration is complete. See ARCHITECTURE.md and DECISIONS.md D-032/D-033.

Do not begin another training experiment or modify rewards, PER or architecture until a specific hypothesis and comparison have been selected.

See `DIAGNOSTICS.md` for interpretation, `TRAINING_STATUS.md` for experimental measurements and `ROADMAP.md` for pending milestones.

## Completed controlled mate/stalemate experiment - 14 November 2026

Implemented deterministic pair generation, symmetry-family splitting, optional
checkpoint evaluation, explicit full-batch adjustment using the existing agent,
and a separate CSV-loaded diagnostic control with aggregate and individual
measurements at steps 0, 10 and 100. Evaluation remains the default.

The CPU run used 506 adjustment pairs, 141 reserved pairs and seven controls.
At step 100, pair preference was 100% / 97.872340% on adjustment / evaluation;
greedy mate rates were only 21.541502% / 14.184397%. Control mate MAE rose to
0.634858 and greedy mate count fell to zero. No adjusted weights were saved.
The general mate-selection problem remains unresolved. No algorithm, reward,
PER or architecture change follows from this experiment.

# Original ROADMAP.md

# ROADMAP

## Active sequence - demonstration-assisted DQN

This sequence supersedes diagnostic next-step priorities in the historical
phases below; unchecked historical items are deferred, not an obligation to
complete them before ingestion.

Immediate priority (6 December 2026): consistently defeat RandomAgent. Prefer a
small practical training/evaluation script over completing generalized infrastructure.
Wins in balanced full games are the primary measure; tests and puzzle accuracy
support correctness and diagnosis but do not establish playing strength.

- [x] 1. Extract reusable reward composition; reported 74 specific / 551 full-suite tests.
- [x] 2. Human Lichess PGN ingestion, including completed non-board-terminal games.
- [x] 3. Lichess mate-in-one, mate-in-two and mate-in-three puzzle ingestion.
- [x] 4. Simplified DQfD-inspired demonstration learning on the existing spatial model (update-level API).
- [x] 4.1. Standalone mathematical multi-positive preference loss (63 focused tests).
- [x] 4.2. Separate accepted-action preparation: recorded human moves; recorded tactical moves plus immediate checkmates, without chess search.
- [x] 4.3. Combine recorded demonstration TD and preference learning; independently approved, 903 tests passed.
- [x] 5. Prepare initial datasets with provenance, source separation and reproducible splits.
- [ ] 6. Pretraining and predefined playing-strength evaluation: attempts 1 and 2 complete; 70% win target unmet.
- [ ] 7. Continued RL: online-only continuation runner implemented; experiment awaits approval.

Implemented and approved: one bounded local-PGN/CSV runner with preparation-only
mode, whole-item identity separation, accepted-action association, explicit update
budget/target synchronization, existing checkpoint save and balanced RandomAgent
evaluation. Initial local datasets are prepared: 300 human games with both ratings
>=1600 and 3000 puzzles (1500/1000/500 mateIn1/2/3). Seed-42 preparation yields
24,388 training and 2,065 holdout records; see CURRENT_STATE.md for measurements.
Approved attempt 1 completed 5,000 updates: final wins 10/100 and 9/100, versus
1/100 initially in each seed block. Attempt 2 changed only preference_weight to 1.0
from a fresh seed-42 model: 15/100 and 10/100 wins. The repeated behavior diagnostic
produced fewer wins and more repetition despite better held-out tactical selection.
See TRAINING_STATUS.md. No dataset framework,
mixed replay, new numerical safeguards or spatial refactoring is a prerequisite.
The approved online-only continuation protocol is implemented in
`scripts/train_online.py`; implementation review and explicit training approval
are next. No third experiment has run. The criterion remains
at least 70% outright wins in each of two independently seeded balanced blocks.

Maximum budget: three controlled training attempts for this new milestone,
including pretraining/continued-RL runs, not three per stage. Two have run; one remains.
Define the attempt protocol before execution; revisit the approach after the
budget rather than adding runs automatically. Primary success: actual playing
strength improvement, immediately measured by consistent RandomAgent wins rather
than draw-heavy score alone. Approximately 1200 Elo is a longer-term goal, not achieved.
Endgame tablebase demonstrations are a later possibility, outside the first
implementation sequence. Both ingestion paths and shared transition construction
are implemented, as are milestone 4.1 standalone loss and 4.2 accepted-action
preparation and 4.3 combined TD/preference updates. The practical preparation/training
runner, initial data preparation and first two pretraining runs are complete; consistent
RandomAgent victories and mixed replay remain unachieved/deferred respectively.
Milestone 4.3 final verification passed 106 focused, 542 related regression and
903 full-suite tests, including CUDA; whitespace checks passed. Version 0.9.5 is
committed (`f587175`) and tagged locally after another 903-test full-suite pass.
The new runner is outside that release. Attempts 1 and 2 are recorded in TRAINING_STATUS.md.
Runner verification: 19 focused, 524 related regression and 922 full-suite tests
passed, including CPU/CUDA fixture coverage; CLI help and whitespace checks passed.
Milestone 4.2 validation on 3 December passed 70 focused, 311 combined related
regression and 816 full-suite tests; all whitespace checks passed.
Milestone 4.1 validation passed 746 full-suite tests, including 63 new loss tests.
The ingestion baseline passed 683 tests, including 74 human PGN and 58 puzzle tests. These are regression results, not evidence of
improved tactical performance or playing strength.

This roadmap distinguishes implemented milestones from validation that is still outstanding.

## Phase 1 — Core chess/RL infrastructure

- [x] Chess environment
- [x] Board encoder
- [x] Action encoder
- [x] Legal action masking/filtering
- [x] Original CNN DQN
- [x] Replay buffer

## Phase 1.1 — State and action completeness

- [x] Encode side to move
- [x] Encode White and Black castling rights
- [x] Encode en-passant target square
- [x] Expand board representation from 12 to 18 channels
- [x] Represent promotions explicitly
- [x] Support queen, rook, bishop and knight promotion
- [x] Expand action space from 4096 to 4272 actions

## Phase 2 — Original DQN training pipeline

- [x] DQN vs RandomAgent
- [x] Replay sampling and Bellman updates
- [x] Multi-episode training
- [x] Target-network synchronization
- [x] Epsilon scheduling after successful episode training
- [x] Training metrics
- [x] `TrainingSummary`

## Phase 3 — Executable training workflow and persistence

- [x] Main training execution
- [x] Console progress reporting
- [x] Periodic checkpoints
- [x] Resume from `latest.pt`
- [x] Replay-buffer persistence
- [x] Checkpoint metadata support

## Phase 4 — Color support and evaluation

- [x] Learner plays White and Black
- [x] Agent-perspective rewards
- [x] Alternating training colors
- [x] Greedy RandomAgent evaluation
- [x] Balanced White/Black evaluation
- [x] Evaluation scoring
- [x] `best.pt` selection
- [x] Greedy diagnostic PGN export

## Phase 5 — Frozen-opponent self-play

- [x] Independent frozen policy opponent
- [x] Generic learner-vs-opponent episode engine
- [x] Multi-episode frozen-opponent training
- [x] Alternating colors in self-play
- [x] Independent target-network and opponent refresh schedules
- [x] Integrate original DQNCNN self-play into `main()`
- [ ] Add stronger/historical opponent evaluation when justified
- [ ] Champion-vs-challenger promotion system if/when a promotion criterion is defined

## Phase 6 — Original-DQN learning diagnostics

- [x] Diagnose high truncation rate
- [x] Record claimable-draw state at truncation
- [x] Keep chess termination semantics after diagnosis
- [x] Add terminal Bellman treatment and `-0.1` penalty for artificial truncation
- [x] Add material-based reward shaping
- [x] Separate chess outcome from shaped reward
- [x] Diagnose replay TD-error distribution
- [x] Compare standard and Double-DQN targets diagnostically
- [x] Implement Prioritized Experience Replay
- [x] Diagnose legal-action Q-value separation
- [x] Add small ordinary step penalty
- [x] Conclude from documented experiments that these changes had not yet established reliable greedy play

## Phase 7 — Alternative State-Action DQN

- [x] Preserve original DQNCNN in parallel
- [x] Implement explicit State-Action network
- [x] Structured action decoding and embeddings
- [x] Shared Q-head
- [x] Reuse state encodings across candidate actions
- [x] Batch selected state-action pairs
- [x] Batch legal-next-action maxima
- [x] Implement `StateActionDQNAgent`
- [x] Support PER weights and TD-error priority updates
- [x] Support agent serialization/checkpoints
- [x] Complete short end-to-end CPU RandomAgent training smoke test
- [x] Run controlled validation beyond smoke-test level
- [x] Add reproducible State-Action CPU probe with controlled initialization, training and evaluation seeds
- [x] Run controlled 100-episode and 500-episode CPU probes
- [x] Diagnose whether claimable draws explain persistent greedy truncation
- [x] Add material diagnostics for truncated training and greedy evaluation games
- [x] Establish that truncated State-Action games are generally heavily
  simplified rather than retaining most starting material
- [x] Reuse the existing PGN infrastructure to save the first truncated greedy
  State-Action evaluation game within a bounded number of attempts
- [x] Add and test a diagnostic utility that reports the greedy legal action,
  best Q-value and best-vs-second-best Q-value gap
- [x] Reconstruct the saved truncated PGN against the final policy and verify
  that all recorded learner moves match reconstructed greedy choices
- [x] Inspect complete legal-action Q-value distributions throughout the
  truncated game, including top-two gap, mean, minimum, standard deviation
  and range
- [x] Diagnose Bellman-target and TD-error distributions in the final training
  replay and in the exact replay of the saved truncated greedy game
- [x] Audit State-Action transition semantics from episode construction through
  replay and Bellman target calculation
- [x] Diagnose observable replay diversity and compare training-replay
  concentration with the exact truncated greedy diagnostic trajectory
- [x] Run controlled gamma and artificial-truncation-penalty experiments and
  establish that neither tested change resolves persistent greedy truncation
- [x] Diagnose aggregate PER treatment of `done=True` replay transitions and
  establish that they are oversampled relative to their replay frequency

- [x] Distinguish genuine chess terminal transitions from artificial
  truncations and measure their replay frequency, priority distribution and
  PER sampling-probability share separately
- [x] Verify category PER probability arithmetic with unequal-priority tests
- [x] Instrument actual PER selections during State-Action training
  without modifying the replay sampler or training algorithm
- [x] Measure historical outcome-category sampling in the controlled
  100-episode baseline
- [x] Verify that non-terminal State-Action transitions consult
  target-network future values
- [x] Numerically verify the non-terminal Bellman target
- [x] Run a controlled experiment on artificial-truncation
  bootstrapping semantics; no greedy improvement demonstrated
- [x] Propagate truncation-bootstrapping configuration to
  final greedy diagnostic-game recording
- [x] Design and run a bounded one-step capture-learning test and a five-seed original/spatial A/B comparison
- [x] Add experimental destination-square features and a spatial Q-head for terminal capture training
- [x] Complete spatial non-terminal legal-next-action maxima and policy/target integration tests
- [x] Run initial 100-episode spatial full-game CPU probe against RandomAgent

- [x] Implement reproducible KQK mate-in-one position generation
- [x] Implement agent-selected mate-in-one attempts with terminal rewards
- [x] Validate mate-in-one learning over 5, 20 and 50 training rounds
- [x] Reach 83.5% held-out greedy accuracy in the 50-round KQK experiment
- [ ] Validate mate-in-one learning across independent seeds
- [ ] Evaluate mate selection on more diverse material configurations
- [ ] Compare epsilon-decay schedules under controlled conditions
- [ ] Add reusable checkpoint persistence for the mate-learning experiment

- [x] Implement mate-in-one CSV extraction and replay seeding
      for fresh full-game spatial DQN training
- [x] Run a 50-episode CUDA training experiment with
      199 seeded mate positions and 295 transitions
- [x] Audit mate conversion across 50 greedy games
      (2/121 opportunities converted)
- [x] Diagnose mate-selection accuracy on seeded and
      encountered positions (29/199 and 2/89)
- [x] Match generated mate transitions against final replay content
      and distinguish content compatibility from proven provenance
- [x] Compare replay Q, Bellman targets and TD errors for compatible
      mate transitions and other replay outcome categories
- [x] Diagnose the relative Q ranking of mating and non-mating actions
      on seeded and encountered mate positions
- [x] Compute expected Bellman targets for non-mating alternatives
      under uniform RandomAgent replies
- [x] Separate expected immediate reward from discounted bootstrap
      without changing the original Bellman target
- [x] Validate the Bellman-component decomposition against the
      previous full diagnostic
- [ ] Establish the historical sampling frequency of individual
      seeded mate transitions during optimization
- [ ] Investigate terminal-action Q misvaluation and incorrect
      relative ranking of mating versus non-mating actions
- [ ] Distinguish bootstrap estimation errors from immediate-reward
      incentives using a controlled comparison
- [ ] Evaluate mate selection on genuinely independent held-out
      position distributions
- [ ] Decide whether reward shaping, PER or optimization changes
      are justified by the diagnostic evidence
- [ ] Repeat spatial evaluation across seeds and isolate architecture from truncation-bootstrapping settings
- [ ] Diagnose the remaining cause of persistent greedy truncation and the
  100-to-500-episode learning plateau
- [ ] Compare greedy performance with original DQNCNN
- [ ] Decide whether State-Action remains parallel or becomes the primary model
- [ ] Integrate State-Action into frozen-opponent self-play only if validation warrants it

## Phase 8 — Workflow/reproducibility improvements

- [x] Add CLI configuration to `run_state_action_probe.py` (architecture and episode count first) with tests
- [x] Record reproducible experiment configuration alongside diagnostic output
- [x] Add periodic State-Action probe checkpoints using existing agent and replay-buffer serialization
- [x] Isolate probe checkpoints in unique per-execution directories to prevent overwriting previous runs
- [x] Add integration testing for checkpoint creation and restoration
- [x] Implement explicit checkpoint resume for the State-Action probe, including configuration validation, replay restoration and cumulative episode numbering
- [ ] Define and test exact reproducibility guarantees for resumed experiments against uninterrupted training
- [ ] Declare runtime/development dependencies in project metadata or an equivalent reproducible environment specification
- [x] Persist Python, NumPy, PyTorch CPU and CUDA RNG states in checkpoints and restore them when explicitly requested
- [x] Track cumulative completed episodes in State-Action probe checkpoint metadata for resumed training
- [x] Add explicit CPU/CUDA selection for the experimental State-Action probe and CUDA-aware timing
- [x] Validate neural updates on an RTX 4060 Laptop GPU and perform an initial 10-episode CPU/CUDA comparison
- [ ] Benchmark CPU/CUDA under more closely matched update counts if precise performance estimates become necessary
- [ ] Consider device support for the original DQNCNN `main()` workflow only if justified

## Phase 9 — Longer-term work

- [ ] Stronger evaluation methodology
- [ ] Hyperparameter tuning
- [ ] Longer controlled training experiments
- [ ] Improved state representation if diagnostics justify it
- [ ] Version 1.0 criteria and release

## Controlled mate/stalemate diagnostic - November 2026

- [x] Generate deterministic KQK mate/stalemate pairs and separate symmetry families.
- [x] Evaluate original checkpoint and run the fixed 100-update terminal-pair diagnostic.
- [x] Measure seven original controls separately at steps 0, 10 and 100.
- [x] Diagnose which legal alternatives outrank the best mate on 141 reserved KQK positions using the original checkpoint without training (10/141 greedy mates).
- [ ] Resolve reliable global greedy mate selection; pair discrimination alone does not complete this milestone.
