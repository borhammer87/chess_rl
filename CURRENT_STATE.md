# CURRENT STATE

## Active milestone - 6 December 2026

The open-ended diagnostic cycle is closed as a development priority, not as a
claim that its causal questions are solved. The active direction is
**demonstration-assisted DQN**, retaining Spatial State-Action DQN, encoders and
existing reward semantics. Milestone 4.1, the standalone mathematical demonstration
preference loss, and milestone 4.2, accepted-action preparation, are complete.
Milestone 4.3, integration with existing TD learning, is complete and independently
approved. Version 0.9.5 is prepared locally; commit and tag await approval.

The immediate priority is **consistently defeating RandomAgent**. Playing strength,
not infrastructure completeness or test count, is the primary progress measure.
The next proposal is a small local-PGN/CSV runner that prepares a bounded dataset,
trains the existing spatial agent, saves it and reuses RandomAgent evaluation.
No additional robustness work, architecture optimization or mixed replay is needed
before this first controlled training path. The runner is not implemented yet.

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
playing-strength measurements; they were not rerun for this documentation closure.
`train_demonstration_step()` combines recorded-action TD and preference loss in one
update, preserving existing Bellman/reward semantics. Device, observation, scalar
and pre-/post-backward rejection contracts are documented in ARCHITECTURE.md.
Finite gradients do not guarantee safe extreme Adam updates. Spatial encoding is
repeated per legal action and validation causes synchronization; no optimization
or benchmark is added. Offline bootstrap overestimation, opponent-reply mismatch,
margin/return conflict, missing TD targets for alternative accepted mates, incomplete
supervision and observation aliasing remain experimental risks.

Not implemented: a demonstration training runner,
dataset preparation, demonstration pretraining,
or mixed demonstration/online training. Existing experimental mate-CSV utilities
remain separate from the new ingestion modules. No demonstration-assisted training
has been performed; ingestion correctness does not establish improved play.

1. Reward composition extraction - completed (`transition_reward()`).
2. Human PGN ingestion - completed.
3. Lichess puzzle ingestion - completed.
4. Simplified DQfD-inspired demonstration learning - update-level implementation complete:
   4.1 mathematical loss, 4.2 accepted-action preparation and 4.3 TD integration.
5. Training dataset preparation - planned.
6. Pretraining and evaluation - planned.
7. Continued reinforcement learning with demonstrations and agent-generated experiences - planned.

The new milestone has a maximum of **three controlled training attempts**;
none has been run. Define budgets, evaluation protocol and success criteria
before each attempt. No automatic fourth attempt or unlimited diagnostic loop.
Define a win-rate criterion over balanced, independently seeded RandomAgent games;
draw-heavy score improvements alone do not establish consistent victories. Actual
full-game playing-strength improvement is the primary criterion; puzzle accuracy
and loss are supporting measures. Approximately **1200 Elo** is a
longer-term objective, not a measured rating or an established result.

The sections below preserve earlier functionality and evidence. Historical
next-step instructions are superseded by this active sequence. See
[DECISIONS.md](DECISIONS.md) D-030 for rationale and
[ARCHITECTURE.md](ARCHITECTURE.md) for the implemented ingestion contract and limits.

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
is unchanged; practical demonstration training and evaluation orchestration is next.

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
collaborative approval cycle in [PROJECT_RULES.md](PROJECT_RULES.md), sections 2-4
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

Propose the smallest local-data training/evaluation runner for separate review and
approval, reusing completed ingestion, accepted-action preparation and combined
updates. Human records accept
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
