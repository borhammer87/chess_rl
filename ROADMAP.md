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
- [ ] 5. Prepare datasets with provenance, source separation and reproducible splits.
- [ ] 6. Pretraining and predefined playing-strength evaluation.
- [ ] 7. Continued RL with separate demonstrations and agent-generated experience.

Next proposed implementation: one bounded local-PGN/CSV runner with preparation-only
mode, whole-item identity separation, accepted-action association, explicit update
budget/target synchronization, existing checkpoint save and balanced RandomAgent
evaluation. This supplies only the practical glue needed for steps 5-6; it is not
implemented or approved for execution yet. No dataset framework, mixed replay,
new numerical safeguards or spatial refactoring is a prerequisite. Dataset choices,
hyperparameters and a quantitative win-rate criterion require approval before a run.

Maximum budget: three controlled training attempts for this new milestone,
including pretraining/continued-RL runs, not three per stage. None has run.
Define the attempt protocol before execution; revisit the approach after the
budget rather than adding runs automatically. Primary success: actual playing
strength improvement, immediately measured by consistent RandomAgent wins rather
than draw-heavy score alone. Approximately 1200 Elo is a longer-term goal, not achieved.
Endgame tablebase demonstrations are a later possibility, outside the first
implementation sequence. Both ingestion paths and shared transition construction
are implemented, as are milestone 4.1 standalone loss and 4.2 accepted-action
preparation and 4.3 combined TD/preference updates. Dataset preparation, a practical
training runner, pretraining and mixed replay remain pending.
Milestone 4.3 final verification passed 106 focused, 542 related regression and
903 full-suite tests, including CUDA; whitespace checks passed. Version 0.9.5 is
prepared, not committed or tagged. No demonstration-assisted training has run.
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
