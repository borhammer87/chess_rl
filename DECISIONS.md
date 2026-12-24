# DECISIONS.md

## Purpose

Chronological architectural decision record. Older decisions remain here when later decisions supersede them so that the evolution of the project stays understandable. `CURRENT_STATE.md` is the authority for the present HEAD snapshot.

## D-001 — Use a CNN-based DQN

### Status
Accepted.

### Decision
Use a convolutional Deep Q-Network as the original learning architecture for board-state evaluation and discrete chess actions.

### Motivation
The project is educational and intentionally develops the DQN pipeline component by component while using a spatial model suitable for board tensors.

### Alternatives considered
Tabular Q-learning, non-convolutional networks and policy-gradient-first designs.

### Consequences
The project requires a fixed state tensor, action encoding, replay memory, policy/target networks and legal-action handling.

## D-002 — Board representation uses 12 piece channels

### Status
Superseded by D-016.

### Decision
Initially encode only the six White and six Black piece types as 12 planes.

### Motivation
Start with the smallest clear board representation while building the pipeline incrementally.

### Alternatives considered
Richer chess-state features from the start.

### Consequences
The initial representation omitted turn, castling and en-passant state. D-016 later expanded it to 18 channels.

## D-003 — Fixed action space of 4096 origin/destination actions

### Status
Superseded by D-017.

### Decision
Initially encode actions as `from_square * 64 + to_square`.

### Motivation
A simple fixed output space made the first DQN and legal masking straightforward.

### Alternatives considered
Move lists of variable length and structured action models.

### Consequences
Moves sharing origin/destination, especially different promotion pieces, could not be distinguished. D-017 later expanded the action space.

## D-004 — Automatically prefer queen promotion

### Status
Superseded by D-017.

### Decision
Under the original 4096-action representation, resolve ambiguous promotion actions as queen promotion.

### Motivation
The original action ID could not encode promotion type.

### Alternatives considered
Expanding the action space immediately or introducing a separate promotion head.

### Consequences
Underpromotion could not be learned. D-017 removed the need for this fallback by representing promotion types explicitly.

## D-005 — Apply legal action masking after inference

### Status
Accepted.

### Decision
Restrict greedy fixed-output DQN selection to actions legal in the current chess position rather than asking the network to learn legality from reward.

### Motivation
Chess legality is known exactly and should not consume learning capacity.

### Alternatives considered
Penalizing illegal actions or changing the network output dynamically.

### Consequences
The network may output arbitrary values for illegal actions, but they cannot be selected greedily.

## D-006 — Exploration samples only legal moves

### Status
Accepted.

### Decision
Epsilon exploration chooses among legal chess moves only.

### Motivation
Exploration should investigate valid game behavior rather than waste transitions on impossible actions.

### Alternatives considered
Uniform sampling across the full action space followed by rejection/penalty.

### Consequences
Every exploratory action can be executed by the environment.

## D-007 — ChessEnv accepts `chess.Move` objects

### Status
Accepted.

### Decision
Keep action IDs outside the environment; `ChessEnv.step()` receives legal `chess.Move` objects.

### Motivation
Separate chess rules/environment concerns from neural-network action representation.

### Alternatives considered
Making the environment decode integer DQN actions.

### Consequences
Training/action-selection code is responsible for encoding and decoding actions.

## D-008 — ChessEnv returns independent board copies

### Status
Accepted.

### Decision
`reset()`, `get_state()` and `step()` expose copied board states rather than the mutable internal board object.

### Motivation
Prevent accidental external mutation of environment state.

### Alternatives considered
Returning the internal board directly.

### Consequences
Callers can inspect returned boards safely at a small copying cost.

## D-009 — ReplayBuffer uses bounded deque storage

### Status
Accepted.

### Decision
Store replay transitions in a bounded `deque`, later paired with a bounded priority deque.

### Motivation
Automatic FIFO eviction gives simple fixed-capacity replay memory.

### Alternatives considered
Manual ring buffers or unbounded lists.

### Consequences
Old experiences are discarded when capacity is reached. PER priorities must stay index-aligned with transitions.

## D-010 — Use policy and target networks

### Status
Accepted.

### Decision
Maintain a trainable policy network and a separately synchronized target network.

### Motivation
Reduce instability from using the same rapidly changing network for both current estimates and Bellman targets.

### Alternatives considered
A single network for both roles.

### Consequences
Training orchestration must schedule target synchronization independently of other updates.

## D-011 — Environment reward is terminal and from White's perspective

### Status
Accepted for the environment; extended by D-015 and later shaping decisions in the training layer.

### Decision
`ChessEnv` returns `+1` for a White win, `-1` for a Black win and `0` for draws or unfinished games.

### Motivation
Keep the environment simple and color-neutral from the trainer's point of view.

### Alternatives considered
Agent-relative environment rewards or dense environment shaping.

### Consequences
Training code must convert reward to learner perspective. Dense shaping belongs above the environment.

## D-012 — Build training incrementally

### Status
Accepted.

### Decision
Add training capabilities in small tested steps rather than implementing a large subsystem at once.

### Motivation
The project prioritizes understanding, testability and architectural clarity.

### Alternatives considered
A single end-to-end implementation pass.

### Consequences
Training responsibilities are split into episode operations, orchestration, results, self-play and persistence modules.

## D-013 — Separate checkpoint state ownership from checkpoint scheduling

### Status
Accepted.

### Decision
Agents/replay objects expose serializable state, `checkpoint.py` composes/restores complete training checkpoints, and training loops decide when checkpoint callbacks fire.

### Motivation
Persistence format and scheduling are different responsibilities.

### Alternatives considered
Hard-code checkpoint timing inside agents or checkpoint helpers.

### Consequences
The same checkpoint helpers can be reused by different training workflows and callbacks.

## D-014 — Select the best checkpoint using normalized chess score

### Status
Accepted.

### Decision
Use balanced evaluation score `(wins + 0.5 * draws) / episodes` and replace `best.pt` only on strict improvement.

### Motivation
Model selection should use chess results, not shaped training reward or loss.

### Alternatives considered
Average reward, training loss, win rate only, or always replacing the best checkpoint.

### Consequences
Truncations and losses score zero; finite evaluation sets can still be noisy. RandomAgent remains a provisional benchmark rather than a final strength measure.

## D-015 — Use agent-perspective rewards with absolute board encoding

### Status
Accepted.

### Decision
Keep board tensors in a fixed absolute orientation while converting White-perspective environment reward to the learner's color perspective.

### Motivation
Support one learner playing either color without changing the established board encoding.

### Alternatives considered
Agent-relative board rotation/recoloring or separate agents by color.

### Consequences
The network must learn color-dependent behavior from absolute features, but training and evaluation can alternate White and Black.

## D-016 — Expand board state representation to 18 channels

### Status
Accepted; supersedes D-002.

### Decision
Keep the 12 piece planes and add White/Black kingside and queenside castling rights, en-passant target and side to move.

### Motivation
Piece placement alone does not uniquely determine legal chess state.

### Alternatives considered
Keep 12 channels or introduce a larger history-based representation immediately.

### Consequences
The model input is 18 × 8 × 8. Older 12-channel model/replay data is architecture-incompatible. Repetition history and move counters remain absent.

## D-017 — Expand action space to represent promotions explicitly

### Status
Accepted; supersedes D-003 and D-004.

### Decision
Preserve actions 0–4095 for non-promotions and add 176 explicit promotion actions, producing `ACTION_SIZE = 4272`.

### Motivation
The original action representation could not distinguish promotion piece type and therefore could not learn underpromotion.

### Alternatives considered
Keep automatic queen promotion or redesign the entire action representation.

### Consequences
All four standard promotion choices are representable. The original DQNCNN output layer changed to 4272 values and older 4096-output checkpoints are incompatible.

## D-018 — Use a periodically updated frozen policy for self-play

### Status
Accepted for the original DQNCNN workflow.

### Decision
Create an independent frozen copy of the learner's policy network as the opponent, select its moves greedily, and refresh it periodically on a schedule independent of target-network synchronization.

### Motivation
A frozen adversary changes more slowly than the live learner and serves a different purpose from the Bellman target network.

### Alternatives considered
Play against the live policy, reuse the target network as opponent, or maintain a second trainable agent.

### Consequences
Opponent and target update frequencies can be tuned independently. Historical pools and champion/challenger promotion remain possible future extensions.

## D-019 — Keep current chess draw termination semantics after truncation diagnosis

### Status
Accepted.

### Decision
Do not automatically end games merely because threefold repetition or the fifty-move rule is claimable. Record those claimable states when the artificial training horizon is reached and retain greedy PGN diagnostics.

### Motivation
Repository-recorded diagnostics found that claimable draws explained only a minority of truncations; non-progressing policy behavior remained the larger issue.

### Alternatives considered
Automatically claim draws, increase the horizon, or treat all truncations as equivalent.

### Consequences
Environment semantics stay close to the existing `python-chess` game-over behavior, while training diagnostics distinguish draw-related from other truncations.

## D-020 — Penalize artificial training truncation in replay

### Status
Accepted experimentally.

### Decision
When `max_agent_steps` is reached before real chess termination, add `TRUNCATION_PENALTY = -0.1` to the final learner transition and store that replay transition as terminal with no legal next actions.

### Motivation
Previously, artificial horizon termination supplied no direct negative signal and still allowed Bellman bootstrapping beyond the generated trajectory.

### Alternatives considered
Zero truncation reward, a per-move penalty, material shaping, or simply increasing the horizon.

### Consequences
Chess environment termination remains unchanged, reporting still distinguishes truncation from loss, and the `-0.1` value remains experimental.

## D-021 — Add small material-based reward shaping

### Status
Accepted experimentally.

### Decision
Add `0.01 *` the learner-perspective change in conventional material balance across a complete learner transition, while preserving canonical terminal reward and the separate truncation penalty.

### Motivation
The repository-recorded truncation-penalty experiment did not provide enough learning signal to establish reliable play.

### Alternatives considered
Stronger terminal/truncation rewards, other dense chess heuristics, or no shaping.

### Consequences
Training reward no longer equals chess outcome. Outcome classification must use the actual game result. Replay generated under different reward semantics should not be mixed casually.

## D-022 — Use Prioritized Experience Replay

### Status
Accepted experimentally and implemented.

### Decision
Use PER in the main replay-training path with `alpha=0.6`, `beta=0.4` and priority epsilon `1e-6`. Sample with replacement, apply normalized importance-sampling weights and update priorities from absolute TD error.

### Motivation
Repository diagnostics found rare experiences with substantially larger TD errors, while a diagnostic standard-DQN vs Double-DQN target comparison did not show a practical difference in the analysed sample.

### Alternatives considered
Keep uniform replay, implement Double DQN next, enlarge the network, or change several mechanisms at once.

### Consequences
Replay persistence includes priorities and agents expose TD errors for updates. The documented initial PER experiment did not establish a clear greedy RandomAgent improvement, so PER is retained without claiming it solved policy quality.

## D-023 — Preserve the original DQN while developing an explicit State-Action DQN

### Status
Accepted experimentally.

### Decision
Add `StateActionDQN` and `StateActionDQNAgent` alongside, not instead of, the original `DQNCNN`/`DQNAgent`.

Represent each action through from-square, to-square and promotion type, reuse the existing external action IDs, and evaluate `Q(s, a)` through a shared head. Encode each state once when scoring multiple candidate actions and batch state/action evaluation where possible. Terminal next states receive future value zero and are excluded from legal-next-action max evaluation.

Keep PER compatibility and the existing checkpoint state interface. Validate integration first with a short CPU end-to-end RandomAgent training smoke test.

### Motivation
Original-DQN diagnostics suggested that the fixed 4272-output formulation might not discriminate useful legal actions well enough. An explicit state-action function is a controlled architectural alternative while preserving a known baseline and the rest of the training infrastructure.

### Alternatives considered
Replace the original DQN immediately, keep modifying only reward/PER, enlarge the fixed-output network, or redesign the entire training stack simultaneously.

### Consequences
Two model families now coexist. The State-Action model has pipeline-level CPU smoke-test coverage but no demonstrated long-run or comparative strength. It is not yet integrated into frozen-opponent self-play or `main()`. Any future promotion to the primary architecture requires evidence rather than assumption.

## Historical unresolved decisions

The repository does not yet decide:

- whether State-Action should replace or remain alongside the original DQNCNN;
- whether/when State-Action should enter frozen-opponent self-play;
- which part of the current State-Action learning setup is primarily responsible for the persistent truncation and apparent plateau;
- when training scale would justify explicit device/CUDA support;
- what stronger evaluation or champion-vs-challenger promotion criterion should eventually be used.

These should be decided from future repository evidence, not inherited as already-set next steps.

## D-024 — Diagnose State-Action learning before scaling training or prioritizing CUDA

### Status
Accepted experimentally.

Diagnostic next-step priority superseded by D-030; historical evidence retained.

### Decision
After reproducible State-Action CPU probes at 100 and 500 training episodes, do not treat longer training or explicit CUDA support as the automatic next step.

Keep the current State-Action architecture in parallel with the original DQNCNN and diagnose the persistent greedy truncation and apparent learning plateau before scaling the same training configuration further or integrating State-Action into frozen-opponent self-play.

### Motivation
The controlled 100-episode probe produced a balanced greedy RandomAgent score of `0.113` with `29/40` truncated evaluation games. Extending otherwise equivalent training to 500 episodes again produced a score of `0.113`, with `32/40` truncated games, even though epsilon reached its configured floor of `0.1000`.

The 500-episode CPU run completed in approximately 14.5 minutes, so current evidence does not identify CPU execution time as the primary development bottleneck.

### Alternatives considered
Continue directly to 1,000 or more episodes, implement CUDA first, immediately tune several hyperparameters, or integrate State-Action into frozen-opponent self-play.

### Consequences
The next development phase is diagnostic rather than scale-oriented. CUDA remains a valid future optimization if training scale later justifies it. Longer training, reward changes, replay/PER changes, epsilon changes and self-play integration should be justified by diagnostic evidence rather than introduced together.


## D-025 — Keep artificial-truncation bootstrapping optional

### Status
Accepted experimentally.

### Decision
Allow artificial episode truncations to retain legal next actions
and bootstrap Bellman targets through `bootstrap_truncation=True`.

Preserve `bootstrap_truncation=False` as the default for existing
training and evaluation callers.

Keep chess outcomes and artificial truncation reporting independent
of Bellman terminality.

Allow final greedy diagnostic-game recording to use the same
bootstrapping semantics without changing evaluation scoring.

### Motivation
Artificial training horizons do not necessarily represent real
terminal chess positions.

A controlled 100-episode experiment tested bootstrapping while
preserving the existing truncation penalty and other baseline settings.

Both the baseline and experimental runs achieved a final balanced
greedy RandomAgent score of 0.113.

### Alternatives considered
Always bootstrap artificial truncations, always treat them as
Bellman-terminal, or remove the artificial training horizon.

### Consequences
Both truncation treatments remain available for controlled experiments.

No improvement in greedy chess performance has been demonstrated.

The corrected final-policy diagnostic-game TD measurements have
not yet been collected.


## D-026 — Retain a parallel spatial State-Action variant for validation

### Status
Accepted experimentally; validated in the parallel full-game RandomAgent probe,
not promoted to the main self-play path.

### Decision
Keep `SpatialStateActionDQN` alongside the original `StateActionDQN` and
`DQNCNN`. Provide the 18 encoded channels of each action's destination
square directly to its Q-head. Non-terminal evaluation and target-network
compatibility are implemented and tested; continue controlled validation
before considering replacement of the main self-play model.

### Motivation
In five paired terminal capture-learning runs, the original State-Action
model averaged 50.2% held-out accuracy and the spatial variant 99.4%.
The spatial variant's mean held-out Q gap (`0.03964`) approached the
known reward difference (`0.04`). This supports a spatial representation
hypothesis for the narrow capture task, not general chess strength.

### Alternatives considered
Continue scaling the unchanged State-Action network, replace the main DQN
immediately, or add broader chess-specific features before validating this
single change.

### Consequences
The experimental model remains outside the main `DQNCNN` self-play workflow.
Its larger Q-head and explicit destination lookup are not independently
controlled factors. A first full-game spatial probe improved the RandomAgent
score within one run, but it also used truncation bootstrapping, and repeated
seeds are needed before an architectural promotion.

## D-027 — Explicit and validated State-Action checkpoint resume

### Status
Accepted.

### Decision
Support explicit `--resume` in the experimental State-Action probe, reusing the existing checkpoint infrastructure. Persist the agent, replay buffer, RNG state, terminal-transition labels, cumulative episode count, architecture and training configuration.

Reject resume attempts with missing or incompatible architecture or training-configuration metadata. Interpret `--episodes` as additional training episodes when resuming, and continue saving checkpoints in the original run directory.

### Motivation
Longer experiments must be interruptible without losing learned parameters, optimizer state, exploration progress or replay history. Silent configuration changes would make continued experiments difficult to interpret.

### Alternatives considered
Restart training from saved network weights only, create a separate checkpoint format, silently accept configuration differences, or postpone resume support until exact numerical reproducibility is established.

### Consequences
The experimental probe supports practical training continuation, validated by automated tests and a successful 25 + 25 episode CUDA run. Older checkpoints without the required training configuration are rejected for resume. Exact equivalence with uninterrupted training remains a separate, unverified reproducibility requirement.

## D-028 — Defer reward and replay changes until mate action-value errors are isolated

### Status

Accepted — November 2026.

Diagnostic next-step priority superseded by D-030; historical evidence retained.

### Decision

Retain the current material shaping, step penalty, PER configuration and spatial State-Action architecture while investigating the failure to select immediate checkmates.

Prioritize a controlled diagnosis of action-value estimation and relative action ranking before introducing further training changes.

### Motivation

The November 2026 mate diagnostics established that:

- All 295 generated mate transitions have exact-content matches in the final replay.
- Compatible terminal mate actions have mean Q approximately 0.95 against target +1.
- Non-mating alternatives frequently outrank mating actions.
- Seven alternatives ending immediately in draws have mean Q approximately 1.038 despite target zero.
- Expected immediate rewards are slightly negative on average.
- Only three of 45 alternatives with expected Bellman targets above +1 require positive immediate reward to cross that threshold.

These findings weaken immediate material-reward accumulation as the dominant explanation for the observed action preferences.

They do not establish a unique cause or demonstrate that the reward design is optimal.

### Alternatives considered

- Increase mate-example sampling through PER.
- Change material-based reward shaping.
- Increase penalties for long or truncated games.
- Increase training duration immediately.
- Modify network architecture.
- Continue with a controlled action-value diagnostic before changing training.

### Consequences

No training or reward change is introduced by this decision.

Future modifications should target a specific measured failure and use controlled comparisons.

The next investigation will focus on terminal-action valuation, bootstrap estimation and relative ranking of mating versus non-mating actions.

This decision may be revisited if subsequent evidence demonstrates that reward incentives materially contribute to the observed failure.

## D-029 - Preserve learning mechanisms while diagnosing global action ranking

### Status

Accepted - November 2026, following the controlled mate/stalemate experiment.

Diagnostic next-step priority superseded by D-030; historical evidence retained.

### Decision

Keep the current algorithm, rewards, PER and spatial architecture. Next inspect
global legal-action ranking using the original checkpoint without training.

### Motivation

The existing train_step and optimizer fitted the terminal KQK pairs and improved
pair preference on reserved families. Global greedy mate selection nevertheless
remained low, and mate calibration deteriorated in seven non-KQK controls.
Pair discrimination therefore does not establish correct global action ranking.

### Alternatives considered

Change rewards, PER, architecture or loss; extend or repeat adjustment; select
the step with highest reserved greedy accuracy; or first inspect the competing
legal actions. The diagnostic is preferred because current evidence does not
isolate which learning change would address the observed ranking failures.

### Consequences

No new training, best-step selection or algorithm change is implied. The next
proposal must reuse existing scoring, avoid redundant inference and distinguish
best-mate Q from the previously measured fixed-pair Q. Original-checkpoint
results cannot reconstruct rankings of the unsaved adjusted model. Revisit this
decision only after specific diagnostic evidence supports a controlled change.

## D-030 - Move from open-ended diagnosis to bounded demonstration-assisted DQN

### Status

Accepted direction - November 2026. Supersedes the diagnostic-first next-step
requirements of D-024, D-028 and D-029; preserves their historical evidence and
the existing architecture and reward semantics. As of 29 November 2026, reward
extraction and both ingestion paths are implemented (D-031); demonstration loss
is the next increment and remains unimplemented.

Update - 6 December 2026: milestones 4.1-4.3 are complete (D-032/D-033).
The immediate success target is consistently defeating RandomAgent; infrastructure
completeness is not a prerequisite to the first bounded demonstration run.

### Decision

Retain Spatial State-Action DQN and existing encoders. Develop a simplified
DQfD-inspired approach: existing Bellman learning plus a future demonstration
preference loss over legal actions. Do not claim a full DQfD implementation;
loss details, weights and sampling policy await separate design and approval.
Follow the seven-step sequence in ROADMAP.md; the human and puzzle ingestion
steps are now complete.

Use human Lichess games for broad play and Lichess mate-in-one/two/three puzzles
for tactical demonstrations. Keep both distinguishable from ordinary online
agent-generated experience. Tablebase demonstrations may be considered later.
Accept completed human resignations, timeouts and agreed draws without assigning
terminal rewards from headers; preserve complete two-ply transitions with board-
based done flags. See ARCHITECTURE.md for the implemented acceptance policy.

### Motivation

Repeated mate diagnostics found fitting capacity without reliable global action
ranking or general chess strength. Broader human examples and targeted tactics
may provide a more useful action-selection signal than further open-ended
inspection. Existing Q(s,a) supports comparing demonstrated and alternative legal
actions without redesigning the network. This is a testable hypothesis, not a
claim of demonstrated strength or a uniquely established cause of previous failure.

### Alternatives considered

Continue unrestricted diagnostics; repeat narrow KQK fitting; redesign rewards
or the network; implement a complete DQfD system immediately. A small staged
approach keeps changes interpretable and avoids committing to a larger subsystem.

### Consequences

Maximum three controlled training attempts across this new milestone, with
predefined budgets, data splits, baseline/opponents and evaluation criteria.
No automatic fourth attempt. Actual playing-strength improvement is primary;
roughly 1200 Elo is a long-term objective, not a measured result. Human moves
are not guaranteed optimal, puzzle success does not imply game strength, and
exact-game separation does not remove shared-opening or position overlap.
No training, downloads or new loss implementation are authorized by this
record alone. Existing diagnostics remain available as bounded supporting tools.

## D-031 - Atomic demonstration ingestion with separate provenance

### Status

Accepted and implemented - November 2026. Human PGN and Lichess tactical ingestion
complete the ingestion steps of D-030; no demonstration-assisted training has run.

### Decision

Wrap the existing replay Transition in a DemonstrationTransition with current legal
action IDs, player color and starting ply. Share transition construction between
human games and puzzles, reusing encoders, ChessEnv and transition_reward(). Keep
game/puzzle metadata in distinct containers outside ordinary replay transitions.

Validate a whole game or puzzle before returning demonstrations. Preserve recorded
opponent replies and board-derived terminality, without artificial truncation or
rewards inferred from PGN results. Human games contribute both players' complete
intervals; puzzles exclude setup and contribute only the solver's intervals.
Accept completed non-board-terminal human games and omit their incomplete final
interval. Require selected puzzle lines to match mateIn1/2/3 length and end in
actual solver checkmate. Rating is optional metadata; malformed nonempty values
are rejected. Preserve all legal actions without negative labels.

Use versioned mainline-content hashes for human identity and Lichess PuzzleId for
puzzle identity, independently of file provenance and unrelated metadata. Stream
one game/row at a time, report atomic rejections and resume only at safe boundaries.
Propagate I/O failures and stop on ambiguous framing. Python-chess remains the
primary chess/PGN parser; do not introduce a general ingestion framework.

### Motivation

These contracts reuse online reward semantics while retaining enough identity,
legal-action context and provenance for future loss design and whole-item splitting.
Separating reported results from actual board outcomes avoids false terminal targets.

### Alternatives considered

Extend replay/checkpoint formats; emit records before full validation; infer rewards
from results or exhausted solutions; treat all unrecorded moves as incorrect; build
a comprehensive PGN validator or mate solver. These add coupling, corrupt targets
or exceed the ingestion scope.

### Consequences

Existing agents and storage formats remain unchanged. FEN lacks pre-start repetition
history; mate-line validation does not prove shortest forced mate. Shared openings
and transpositions still require attention during future dataset preparation.
Multiple correct actions belong to the next demonstration-loss design. No dataset
preparation, persistence, sampling or training is implemented by this decision, and
the total maximum of three controlled training attempts in D-030 is unchanged.

## D-032 - Separate mathematical preference loss from incomplete chess supervision

### Status

Accepted - 30 November 2026. Milestones 4.1 mathematical loss and 4.2 accepted-
action preparation are implemented as of 3 December 2026. Milestone 4.3 TD
integration is complete as of 6 December 2026 (D-033). Refines D-030 and D-031.

### Decision

Use the generalized multi-positive large-margin objective over legal Q-values:
`max(Q + margin * non_accepted_mask) - max(Q_accepted)`. Keep it as a standalone
PyTorch function with a nonempty accepted subset and positive finite margin.
Use an equivalent ReLU hinge to select zero gradients at zero loss, including the
exact boundary. Tied maxima within each set share gradients equally. Preserve
input dtype, device and autograd; validate inputs without implicit tensor moves.

Keep chess-specific identification outside the loss. Human demonstrations accept
the recorded move. Tactical demonstrations accept the recorded solution move
and all legal immediate checkmates. Direct legal-move enumeration and python-chess
terminal checks are permitted; exploring future opponent responses is not.
No minimax, alpha-beta pruning, recursive forced-mate verification, Stockfish,
engine evaluations or multi-ply chess search will be introduced.

### Motivation

The scalar loss can be tested independently of chess, ingestion and optimization.
Multiple accepted actions avoid imposing a margin between known accepted choices.
The boundary convention prevents unintended ranking gradients on satisfied examples.

### Alternatives considered

Single-positive supervision for every source; ranking every accepted move above
all other moves; discovering alternative forced mates with search; or coupling
accepted-action preparation to loss evaluation. These exceed the chosen policy or
unnecessarily couple distinct responsibilities.

### Consequences

Supervision is intentionally incomplete. Undiscovered alternative multi-ply mating
sequences may receive ranking pressure. Non-accepted legal actions are not labelled
objectively incorrect; their quality may be unknown. Only the best accepted value
must meet the margin, so the loss does not equalize or raise all accepted values.
This narrows earlier broad wording about protecting every valid alternative.

No accepted-action adapter, TD integration, reward change or training is implemented
in milestone 4.1. Ingestion records, agents, networks, replay and checkpoint formats
remain unchanged. The maximum budget remains three controlled training attempts;
none has run. No improvement in playing strength or tactical performance is claimed.

## D-033 - Combine recorded demonstration TD and preference loss at update level

### Status

Accepted, implemented and independently approved - 6 December 2026, milestone 4.3.
Final verification: 903 tests passed. No experimental training has run.

### Decision

Recorded human and tactical transitions contribute both existing one-step TD and
the D-032 preference loss: mean squared recorded-action TD error plus explicit
preference_weight times mean per-record preference loss. Use one combined backward
and optimizer step. Share Bellman calculation with ordinary TD; score stored legal
actions through public spatial-aware interfaces and take the recorded Q from the
same vector. Never fabricate TD targets for unrecorded accepted actions.

The update accepts original-record/accepted-ID pairs and returns detached losses
and absolute TD errors. Sampling, identity, provenance, target synchronization,
epsilon and checkpoint scheduling remain caller-owned. Zero preference weight is
a TD-only control. Preserve rewards, terminal semantics, PER and storage formats.
ARCHITECTURE.md records the final observation/device/scalar validation and limited
pre-/post-backward rejection guarantees. No clipping or optimizer rollback is added.

### Motivation

Preference learning supplies a direct move-ranking signal, while recorded-action
TD retains the existing return-learning objective. Reusing the Bellman calculation
avoids divergent online and demonstration targets. This establishes a usable update
boundary without imposing a dataset framework or experimental schedule.

### Alternatives considered

Preference-only demonstrations, separate backward/optimizer steps, synthetic TD
targets for accepted alternatives, and immediate mixed replay. The accepted scope
uses both objectives on recorded transitions and defers orchestration choices.

### Consequences

Preference and TD gradients can conflict; human replies differ from RandomAgent;
offline bootstrapping can overestimate unsupported actions. Alternative accepted
mates lack direct TD targets. Observation aliasing, incomplete supervision, repeated
spatial encoding and validation synchronization remain limitations, not new work
required before training. Finite gradients alone do not ensure safe Adam updates.

The user prioritizes consistent victories against RandomAgent over infrastructure
completion. A small practical data/training/evaluation script is the next proposal,
not an approved experiment. Retain the three-attempt maximum across pretraining and
continued RL, with predefined budgets and full-game criteria. No strength or Elo
improvement is claimed from implementation or test results.

## D-034 - Labeled controls, concise workflow and hypothesis-driven budgets

### Status

Accepted by the user for 04C and release consolidation, December 2026.
Supersedes the fixed three-attempt cap and exhaustive ordinary-task inspection
requirements in earlier workflow descriptions, including D-030 through D-033.
The three historical runs remain recorded as completed, not reset or erased.

### Decision and motivation

Keep small hypothesis-driven experiments with explicit compute budgets and approval.
Permit clearly labeled hybrid rules in evaluation and measure pure neural outcomes
separately. Reuse existing infrastructure; inspect current status/rules/relevant
code/tests normally and reserve repository-wide audits for major changes or audits.
The 04B/04C controls distinguish programmed conversion from learned fallback play.

### Alternatives and consequences

Continuing the fixed attempt cap, treating hybrid wins as neural learning, adding
rules to production agents, or immediately enlarging networks/training would obscure
the educational question. No production architecture or reward change is made.
The next proposal is a small separated own-game mate-label dataset and supervised
selection study; afterstates and integration depend on evidence. This direction
does not authorize new dataset generation or optimization. Archive historical
status, publish compact reproducibility evidence, and keep large/private artifacts
local. New budgets still need explicit approval; no open-ended experiment loop.
