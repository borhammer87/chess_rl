# Diagnostics

## Current evidence - December 2026 consolidation

04B isolates the immediate-mate intervention: 121 neural versus 757 hybrid wins,
636 converted outcomes, no lost original wins, all 1,000 prefixes verified. This
establishes a conversion bottleneck for these trajectories, not its learning cause.
Pure neural selection converted 121/4,564 encountered mate opportunities.

04C: random+mate wins 524/1,000, capture+mate 853, fresh
seed-42 reference+mate 204, demonstration policies 560 and
671, online hybrid 757. Training contributes useful fallback behavior
relative to the fresh reference and random control, but does not outperform the
simple capture control. These are fixed-policy comparisons on common seeds, not
proof of a unique causal learning mechanism or a training-seed population result.

The parent hybrid encounters mate in 560 games versus 757 for
the online hybrid on the same manifest. That supports better opportunity creation
under the online policy, not stronger pure neural mate recognition. Hybrid games
terminate at their first opportunity, so opportunity-game counts are comparable;
raw repeated-visit counts from long neural games measure something different.

Remaining 04B failures: 243 games, including 149 horizons, 53 repetitions, 21
stalemates, 7 insufficient-material draws, 2 move-count draws and 11 defeats.
Mean final advantage +11.31, median +11; 130 bare opposing kings, including 88
with own rook/queen. Material classes are not proofs of winning positions.

Next question: can a small, well-separated own-game dataset teach the existing
network to select immediate mates on unseen positions without erasing prior skills?
Exact rule labels, game/position-family separation, leakage checks, non-mate controls
and retention metrics should precede training. Supervised learning is a proposal;
afterstates require evidence. No next-phase implementation has begun.

Full measurements: [TRAINING_STATUS.md](TRAINING_STATUS.md) and
[compact evidence](experiments/2026-12-randomagent/README.md).

## Historical diagnostic record

All priorities, attempt budgets and proposed next steps below are dated history,
not current instructions; CURRENT_STATE.md and PROJECT_RULES.md take precedence.

## Current disposition - 25 November 2026

The open-ended diagnostic cycle is no longer the development plan. Its evidence
and unresolved hypotheses are retained below; former priorities and proposed
next diagnostics are historical, superseded by DECISIONS.md D-030.
The bounded sequence and current next implementation are maintained in
[CURRENT_STATE.md](CURRENT_STATE.md) and [ROADMAP.md](ROADMAP.md), rather than this
historical diagnostic record. Diagnostics may support the three controlled training
attempts, but are not an additional unbounded prerequisite milestone.

## Purpose

This document preserves the investigation into why the experimental
State-Action DQN has not yet demonstrated reliable greedy chess play.

Its purpose is not to describe the architecture or preserve every raw
experiment output. It records:

- observed problems;
- hypotheses that could explain them;
- evidence supporting or weakening each hypothesis;
- conclusions that are actually justified by the evidence;
- questions that remain open;
- historical diagnostic priorities and bounded questions supporting the active milestone.

A hypothesis must not be presented as established merely because it is
plausible.

Negative experimental results are useful when they eliminate or weaken a
possible explanation.

## Observed problem

The State-Action DQN trains successfully end to end and produces non-trivial
Q-value differentiation, but greedy evaluation against `RandomAgent` remains
weak and frequently reaches the artificial episode horizon.

The controlled 100-episode and 500-episode probes both produced a balanced
greedy RandomAgent score of `0.113`.

Increasing training from 100 to 500 episodes therefore did not establish
improved greedy performance.

High truncation also remained a persistent feature of evaluation.

The historical objective was to understand this behavior before scaling training
or integrating State-Action into self-play. Experimental CUDA execution has
now been validated; it does not resolve the learning diagnosis.

## Established diagnostic evidence

### Claimable draws do not explain most truncations

Truncation diagnostics distinguish positions in which threefold repetition or
the fifty-move rule could be claimed.

Most truncated games do not have either claim available.

Therefore the high truncation rate cannot be explained primarily as ordinary
chess draws that `ChessEnv` happens not to claim automatically.

Status: strong version rejected.

### Truncated games are materially simplified

Material diagnostics show that truncated games frequently reach positions with
substantially less material than the starting position.

Therefore truncation is not simply the result of games remaining completely
undeveloped for 150 learner decisions.

This does not establish that the resulting play is good or strategically
coherent.

Status: descriptive evidence established; cause remains open.

### Global Q-value collapse is not supported

The exact saved truncated greedy game was reconstructed against the final
policy.

All 150 recorded learner moves matched the reconstructed greedy choices.

Complete legal-action Q distributions showed meaningful ranges in many
positions. The network can also form strong preferences in some situations:
queen promotions in the diagnostic trajectory produced top-two Q gaps of
approximately `0.063` and `0.035`.

However, many ordinary positions had extremely small top-two gaps, including
values near zero.

Therefore the strongest hypothesis that the network assigns effectively the
same Q-value to every legal action is not supported.

A narrower observation remains: the policy frequently has weak separation
between its highest-ranked ordinary actions.

Status: strong global-collapse hypothesis rejected; weak ordinary-action
differentiation remains observed.

### Bellman targets and TD errors have non-trivial variation

The final 10,000-transition training replay showed:

- non-terminal Bellman-target standard deviation: approximately `0.07397`;
- non-terminal selected-Q standard deviation: approximately `0.06323`;
- non-terminal mean absolute TD error: approximately `0.02005`.

The exact 150-transition diagnostic-game replay also showed non-zero target,
Q-value and TD-error variation.

Its final artificial truncation transition had:

- reward / Bellman target: `-0.100000`;
- predicted Q-value: `0.284372`;
- absolute TD error: `0.384372`.

Therefore vanishing TD error or globally constant Bellman targets are not
supported as sufficient explanations.

Status: strong vanishing-learning-signal hypothesis rejected.

### Transition construction and Bellman semantics have been audited

A State-Action learner transition spans:

1. the learner move;
2. the opponent response when the game continues;
3. the next learner decision state.

Reward shaping covers the same interval.

Real chess terminal transitions disable bootstrapping.

Artificial truncations can either disable bootstrapping (the default)
or retain legal next actions for bootstrapping, controlled by
`bootstrap_truncation`.

No implementation error has been identified in this transition path.

Status: audited; no bug established.

### Exact replay duplication is low

The final 10,000-transition training replay contained:

- `1,685` unique action IDs;
- `9,910` unique encoded states;
- `9,977` unique encoded-state/action pairs.

The exact 150-transition truncated greedy diagnostic game contained:

- `105` unique action IDs;
- `149` unique encoded states;
- `149` unique encoded-state/action pairs.

The greedy trajectory nevertheless showed substantially greater action-ID
concentration and visible repeated movement patterns.

Therefore strong exact state/state-action replay redundancy is not supported as
a sufficient explanation.

This does not prove that exploration or chess-position coverage is sufficient.

Status: strong exact-redundancy hypothesis weakened substantially.

## Controlled parameter experiments

### Increasing gamma from 0.99 to 0.995

A controlled probe changed only `gamma` from the baseline `0.99` to `0.995`.

The experiment did not improve greedy evaluation and produced greater
action concentration in the diagnostic trajectory.

This does not prove that `gamma=0.99` is optimal.

It does provide evidence against the specific hypothesis that a small increase
to `0.995` is sufficient to solve the observed delayed-credit problem.

Status: tested; hypothesis not supported by this experiment.

### Increasing truncation penalty from -0.1 to -0.2

A controlled probe changed only the artificial truncation penalty from `-0.1`
to `-0.2`.

The stronger penalty did not reduce greedy truncation and did not establish a
meaningful improvement in policy behavior.

Average episode reward from this experiment must not be directly interpreted as
better or worse than baseline because the reward function itself changed.

The final diagnostic truncation transition still showed a large discrepancy
between its negative terminal target and its positive predicted Q-value.

The production value was restored to `-0.1`.

Status: tested; simply increasing the penalty is not supported as the next
step.

## Prioritized Experience Replay diagnostic

The current training path uses Prioritized Experience Replay with
`PER_ALPHA = 0.6`.

The reproducible baseline replay contained:

- `10,000` transitions;
- `73` transitions with `done=True`;
- `9,927` transitions with `done=False`.

The `done=True` transitions therefore represented only `0.73%` of the retained
replay.

Their priorities were nevertheless larger:

- terminal priority mean: `0.049633`;
- terminal priority median: `0.017887`;
- non-terminal priority mean: `0.007798`;
- non-terminal priority median: `0.004111`.

After applying PER priority scaling, `done=True` transitions received
approximately `1.9182%` of total sampling probability.

Relative to their `0.73%` replay share, this is an aggregate oversampling factor
of approximately `2.628x`.

This establishes that PER does not treat all `done=True` transitions as though
they were sampled uniformly.


### Category-resolved final-replay measurement

The baseline probe now labels retained `done=True` transitions externally by
actual episode outcome, without changing the replay representation:

| Outcome | Count | Replay share | PER probability share | Oversampling |
| --- | ---: | ---: | ---: | ---: |
| Truncation | 54 | 0.5400% | 1.5488% | 2.868x |
| Win | 6 | 0.0600% | 0.1615% | 2.691x |
| Loss | 3 | 0.0300% | 0.0928% | 3.093x |
| Draw | 10 | 0.1000% | 0.1152% | 1.152x |

All 73 terminal transitions are accounted for; category PER shares total
approximately 1.9183% (rounding). Wins and losses are relatively oversampled,
so the strong H1 claim that PER ignores genuine decisive endings is weakened.

However, only nine decisive terminal transitions remain in the replay, and
the combined win/loss probability mass is approximately 0.2543% per draw.
This is not evidence that the learner sees enough decisive endings to learn.

**Measurement boundary:** the category table describes sampling
probabilities in the final replay, not historical sampling counts.

### Actual PER selections during optimization

The controlled 100-episode rerun recorded 412,416 PER selections.

- Non-terminal: 406,265 (98.5085%).
- Artificial truncation: 4,686 (1.1362%).
- Win: 482 (0.1169%).
- Loss: 443 (0.1074%).
- Draw: 540 (0.1309%).

Decisive endings accounted for 925 selections (0.2243%).

This confirms that PER repeatedly samples genuine decisive endings,
but their absolute exposure remains small.

These counts do not measure distinct batches, gradient contribution
or successful propagation of terminal rewards.

Status: final-replay probabilities and historical sampling
frequencies measured; learning impact remains unresolved.


## Active hypotheses


### H1 — Genuine chess endings receive limited absolute exposure

The final replay contains six wins and three losses, compared with
54 artificial truncations.

PER relatively favors decisive endings, and actual sampling records
confirm 482 win selections and 443 loss selections during training.

These 925 selections represent approximately 0.2243% of all
412,416 selections.

The hypothesis that PER ignores decisive endings is not supported.
However, the limited absolute exposure may still constrain learning.

Selection frequency alone cannot establish whether the terminal
signal propagates effectively to earlier decisions.

Status: sampling behavior measured; causal contribution to weak
greedy performance remains OPEN.

### H2 — Artificial horizon terminality may affect learning

Status: experimentally tested; no improvement demonstrated.

The baseline stores artificial truncations as Bellman-terminal
transitions. An optional implementation now permits bootstrapping
while retaining the existing truncation penalty.

A controlled 100-episode experiment enabled
`bootstrap_truncation=True`, preserving gamma, PER configuration,
training horizon and truncation penalty.

The baseline and bootstrapping runs both achieved a final balanced
greedy RandomAgent score of 0.113.

Greedy truncations were 29/40 in the baseline and 30/40 with
bootstrapping.

The experiment therefore did not establish improved greedy
performance. It also does not prove that bootstrapping is harmful
or ineffective under other training conditions.

The final diagnostic-game TD recording was subsequently updated
to support the same semantics, but corrected TD measurements
have not yet been collected.

This hypothesis is no longer the highest-priority next experiment.

### H3 — Ordinary-action credit assignment remains too weak or noisy

The network demonstrates strong preferences in some positions but frequent
near-ties among its highest-valued ordinary actions.

Material shaping, terminal reward, step penalty, discounting and replay
prioritization jointly determine the signal from which these distinctions must
be learned.

Evidence for:

- repeated near-ties among top ordinary legal actions;
- persistent weak greedy behavior despite successful optimization.

Evidence against / limitations:

- TD errors and Bellman targets are not globally collapsed;
- increasing gamma to `0.995` did not solve the behavior;
- stronger truncation penalty did not solve the behavior;
- no isolated experiment has yet established reward/credit assignment as the
  primary cause.

Status: OPEN.

### H4 — Exploration may still be insufficient in a chess-relevant sense

Exact replay duplication is low, but state uniqueness alone does not establish
useful chess coverage.

A replay containing many unique positions can still fail to expose the learner
to sufficiently informative tactical or terminal situations.

Evidence for:

- weak greedy policy despite large observable replay diversity;
- relatively few real episode endings compared with truncations.

Evidence against / limitations:

- the replay is not dominated by exact duplicates;
- no chess-semantic coverage metric has been established.

Status: OPEN.

## Hypotheses currently deprioritized

The following explanations should not currently drive the next experiment
without new evidence:

- claimable draws as the main cause of truncation;
- global Q-value collapse;
- vanishing TD errors;
- strong exact replay duplication;
- simply increasing gamma from `0.99` to `0.995`;
- simply making the truncation penalty more negative.

They are not necessarily impossible contributors. They have merely received
enough contrary evidence that another immediate experiment on them would have
lower diagnostic value.


## Next diagnostic question

The bounded one-step capture task has now been run, including a paired
five-seed original-versus-spatial comparison (see below). The next question
is whether the spatial model can be integrated safely into non-terminal
Bellman training and subsequently improve full-game greedy play.

Before comparing complete games, validate spatial legal-next-action maxima,
policy/target-network compatibility and action-selection consistency.

## Diagnostic discipline

For subsequent investigations:

1. State the hypothesis before changing code.
2. State what observation would support it.
3. State what observation would weaken it.
4. Change one meaningful variable or measurement at a time.
5. Reuse the reproducible probe whenever possible.
6. Preserve the baseline configuration unless the experiment explicitly changes
   it.
7. Separate observed measurements from interpretation.
8. Do not declare a hypothesis solved or rejected more strongly than the
   evidence permits.
9. Record negative results when they eliminate a plausible explanation.
10. Prefer measurements that distinguish competing hypotheses before adding new
    algorithmic complexity.

  
---

## Controlled one-step capture-learning evidence (October 2026)

The State-Action network was trained on terminal, one-step knight captures
where the correct preference is rook over pawn. The material rewards are
`0.05` and `0.01`, respectively. The existing agent optimizer was reused.

With 100 training and 40 held-out positions, 50 updates increased training
accuracy from 48% to 76%, but evaluation accuracy only from 57.5% to 60%.
The final mean correct-minus-incorrect Q gaps were +0.013290 on training
and +0.007471 on evaluation.

With an expanded generator, 300 training and 100 held-out positions,
50 updates increased training accuracy from 50.7% to 64.3%, while evaluation
accuracy changed from 52% to 50%. The final mean Q gaps were +0.004421
on training and +0.000597 on evaluation. Both runs sharply reduced
training loss. See `TRAINING_STATUS.md` for the full measurements.

The runs are not a controlled comparison of dataset size: the generator,
evaluation set and transitions per update changed. These results show
limited learning of the capture preference and no reliable held-out
generalization; they do not prove overfitting or a specific defect.

### Additional hypotheses to discriminate

- **Data/target correctness:** the terminal transitions, action IDs,
  material rewards, Bellman targets and predicted Q-values must be audited
  end to end before changing optimization.
- **Representation/optimization difficulty:** the model receives board
  planes and origin/destination embeddings, not an explicit captured-piece
  feature; learning the spatial relationship may be difficult.
- **Capacity relative to the task:** the CNN, embeddings and Q-head may
  have more capacity than needed for this narrow exercise. A train/eval gap
  is compatible with overfitting but does not establish that capacity is
  the cause. A controlled capacity comparison is premature until the
  data/target audit is complete.

**Highest-value next diagnostic:** verify the construction of a small
set of terminal capture transitions and the exact Q targets and predictions
used by the existing training path. Do not change the architecture, reward
scale or optimizer during that audit.

## Spatial capture comparison: five seeds (October 2026)

**Measured setup:** seeds `42, 43, 44, 45, 46`; per seed, 300 training and
100 held-out capture positions, 50 full-set updates, same position split and
training budget for the original and spatial variants. Capturing the rook
pays `0.05`, capturing the pawn `0.01`. The spatial variant adds the 18 board
channels at the selected action's destination to the Q-head.

| Seed | Original final evaluation | Spatial final evaluation |
| --- | ---: | ---: |
| 42 | 50% | 99% |
| 43 | 47% | 100% |
| 44 | 53% | 100% |
| 45 | 53% | 98% |
| 46 | 48% | 100% |

Mean initial evaluation accuracy: original `51.0%`, spatial `52.4%`.
Mean final evaluation accuracy: original `50.2%` (sample SD `2.8` percentage
points), spatial `99.4%` (sample SD `0.9` percentage points).
The spatial variant outperformed the original in `5/5` paired runs.
Mean held-out correct-minus-incorrect Q gap: original approximately
`-0.00001`; spatial `+0.03964`, near the target reward gap `0.04`.

**Interpretation:** explicit action-conditioned access to destination-square
contents greatly improves learning and held-out generalization for this
specific immediate-capture task. This is not evidence that full-game chess
performance has improved. The spatial Q-head also has 18 additional inputs,
so the comparison does not isolate spatial lookup from increased capacity.
The probe uses terminal transitions only: it does not test non-terminal
bootstrapping or the spatial target network.

**Follow-up:** spatial non-terminal Q maxima, policy/target integration and
non-terminal training are now implemented and tested. The first full-game
spatial probe is summarized below; further seed-controlled comparisons remain
necessary.

## Spatial full-game evidence — 100 episodes (October 2026)

**Observed:** The spatial probe used 100 training episodes, 150 learner steps
maximum, batch 32, minimum replay 1,000, target sync every 10 episodes,
`bootstrap_truncation=True`, and the probe's fixed seeds. Initial balanced
greedy evaluation: 0W / 1D / 11L / 28 truncated, score 0.0125. Final:
8W / 27D / 1L / 4 truncated, score 0.5375 (40 games each evaluation).
Training: 11W / 29D / 4L / 56 truncated, 340.30 seconds; epsilon 0.6274.

**Interpretation:** Strong within-run improvement against `RandomAgent`,
particularly fewer losses and truncations. The final evaluation contains
27 draws, and the saved greedy diagnostic trajectory still repeats moves.
This does not demonstrate general chess strength, consistent conversion of
advantages, or repeatability across seeds. The earlier non-spatial baseline
had different truncation-bootstrapping semantics, so it is not a clean
architecture-only comparison.

**Next question:** Does the improvement persist across independent seeds,
and how much comes from spatial features versus truncation bootstrapping?
First improve diagnostic configurability to make these comparisons repeatable.


## Mate-in-one learning diagnosis — October 2026

**Question:** Can the spatial State-Action DQN learn to select
immediate checkmates from its own actions and rewards?

**Observed evidence:**

- The four-position diagnostic fitted its training examples but
  failed to solve the held-out position.
- In the larger KQK experiment, greedy held-out accuracy increased
  from 4.5% before training to 83.5% after 50 rounds.
- Held-out mean mate Q advantage increased from -0.1160 to +0.2951.
- Training accuracy reached 90.4%, compared with 83.5% on test.

**Interpretation:**

The spatial State-Action DQN can learn useful action preferences
from agent-selected terminal experiences with both successful
and unsuccessful attempts.

The results support generalization within the sampled KQK
distribution, but not generalization to other types of chess
positions.

The remaining train-test gap and single-seed evaluation prevent
stronger conclusions about robustness.

**Next diagnostic question:**

Does the learned mate-selection ability remain reliable across
independent seeds and previously unseen position distributions?

A subsequent experiment should also examine the effect of a slower
epsilon-decay schedule while keeping other training settings fixed.


## Full-game mate learning diagnosis — November 2026

### Question

Why does the spatial State-Action DQN frequently reject available immediate checkmates after training with verified mate-in-one replay transitions?

The investigation distinguishes:

1. Missing or insufficient mate examples in the final replay.
2. Incorrect valuation of mate actions.
3. Overvaluation of non-mating alternatives.
4. Immediate reward incentives favoring continued play.
5. Limited transfer to positions encountered during games.

### Replay evidence

Checkpoint:

`checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt`

The checkpoint contains 7,238 replay transitions.

Content-based matching against the generated mate examples found:

- 199 unique seeded positions.
- 295 generated terminal mate transitions.
- 295/295 generated transitions matched exactly in the final replay.
- 295 distinct compatible replay indices.
- All 295 compatible transitions were terminal and labelled as wins.
- 301 total win-labelled transitions, including six not compatible with the generated examples.
- No ambiguous matches involving the generated examples.

Thus, 295/301 (98.01%) of win-labelled replay transitions were compatible with the generated mate transitions.

Content equality does not independently establish transition provenance.

The presence of these examples in the final replay does not establish their historical PER sampling frequency.

### Replay learning-signal evidence

The checkpoint was evaluated with explicit gamma=0.99.

| Category | Count | Mean Q | Mean target | Mean TD |
| --- | ---: | ---: | ---: | ---: |
| Compatible seeded mates | 295 | 0.950013 | 1.000000 | +0.049987 |
| Other wins | 6 | 0.974895 | 1.013333 | +0.038439 |
| Draws | 6 | 0.015330 | -0.023333 | -0.038663 |
| Losses | 1 | -0.944042 | -1.110000 | -0.165958 |
| Truncated | 37 | 0.305980 | 0.297198 | -0.008782 |
| Non-terminal | 6,893 | 0.464574 | 0.504828 | +0.040254 |

TD is defined as target minus Q.

The 295 compatible terminal mate actions have mean Q approximately 0.95 against a terminal target of +1.

This supports substantial valuation of the stored mate actions, but does not establish correct action ranking or general chess-playing strength.

### Mate-selection evidence

| Metric | Seeded | Games |
| --- | ---: | ---: |
| Unique analyzed positions | 199 | 89 |
| Mate selected | 29 | 2 |
| Selection accuracy | 14.57% | 2.25% |
| Mean maximum mate Q | 0.948442 | 0.749945 |
| Mean best non-mate Q | 0.983655 | 0.803025 |
| Mean mate Q advantage | -0.035213 | -0.053080 |

The replay diagnostic measures Q for stored actions. The position diagnostic measures the maximum Q among mating actions.

These quantities must not be treated as interchangeable.

The difference between the two evaluation sets is compatible with limited transfer, but independence from training has not been established.

### Alternative-action Bellman evidence

For non-terminal alternatives:

| Metric | Seeded | Games |
| --- | ---: | ---: |
| Positions | 192 | 89 |
| Q alternative > Q mate | 164 | 87 |
| Expected Bellman target > +1 | 42 | 3 |
| Q alternative > Q mate and target < +1 | 123 | 84 |
| Q alternative > expected target | 169 | 62 |
| Mean Q alternative minus target | +0.066330 | +0.024671 |

The expected Bellman target enumerates legal RandomAgent replies uniformly. It excludes artificial truncation and uses the target network for non-terminal continuation values.

It is an estimated learning target, not an observed return.

### Immediate reward versus bootstrap

The enriched Bellman diagnostic separates:

`E[target] = E[immediate reward] + E[discounted bootstrap]`

| Metric | Seeded | Games |
| --- | ---: | ---: |
| Non-terminal alternatives | 192 | 89 |
| Mean expected immediate reward | -0.006769 | -0.002120 |
| Mean expected bootstrap | 0.922099 | 0.780474 |
| Mean expected target | 0.915331 | 0.778354 |
| Expected target > +1 | 42 | 3 |
| Positive immediate reward necessary to exceed +1 | 3 | 0 |

Among the 45 non-terminal alternatives whose expected targets exceed +1, only three require a positive immediate reward to cross that threshold.

In the other 42 cases, the discounted bootstrap already exceeds +1.

This weakens the hypothesis that accumulating immediate material rewards is the dominant explanation for the observed preference to continue playing.

It does not prove that reward shaping is optimal or that delayed victory cannot have a greater actual return in some situations.

### Terminal-draw alternatives

Seven seeded positions had a best non-mating alternative that immediately produced a draw.

For all seven:

- Expected immediate reward: 0.
- Bootstrap: 0.
- Expected Bellman target: 0.
- Mean predicted alternative Q: 1.038372.
- In six of seven positions, alternative Q exceeded mate Q.

These cases provide direct evidence of incorrect action-value estimates relative to known terminal targets.

They cannot be explained by future rewards accumulated after the alternative action.

### Diagnostic validation and limitations

The enriched CSV contains 199 seeded and 89 game positions.

Its original Q fields match the earlier detail CSV exactly. The Bellman targets match the previous full diagnostic exactly, with maximum reported difference zero.

The decomposition identity holds with maximum numerical error approximately 5.55e-16.

Checkpoint provenance is supported by the recorded execution command, but the CSV does not independently certify checkpoint identity through metadata or a hash.

The reported zero overlap between evaluation sets does not establish independence from the training replay.

The diagnostic does not measure actual returns from following the alternative actions.

### Current interpretation

The evidence supports three distinct observations:

1. Stored terminal mate actions receive Q estimates close to their targets.
2. Non-mating alternatives are frequently ranked above mating actions and often have Q estimates above their expected Bellman targets.
3. Mate Q estimates are substantially lower on encountered game positions than on seeded positions.

The immediate reward component does not appear to be the dominant cause of alternatives exceeding the +1 target threshold.

The current leading investigation concerns action-value calibration, action ranking and possible limitations in generalization.

These are not yet established as a single causal mechanism.

### Next diagnostic question before the controlled KQK experiment

Which mechanism is responsible for the incorrect ranking of mating versus non-mating actions?

Prioritize a small, controlled diagnostic that distinguishes:

- incorrect valuation of terminal alternatives;
- bootstrap-related value-estimation errors;
- insufficient learning of relative action preferences;
- transfer limitations across different position distributions.

Do not change rewards, PER, network architecture and training duration simultaneously.

A new training experiment should be justified by a specific diagnostic prediction.

## Controlled mate/stalemate evidence - 14 November 2026

### Observed evidence

After 100 terminal-pair updates, adjustment pair preference reached 506/506
with mate/stalemate MAE 0.001578/0.001633. On reserved KQK families, preference
rose from 80/141 to 138/141 and mean fixed-pair margin from 0.006739 to 0.750244.
This demonstrates discrimination capacity and transfer within this sampled KQK
population, not independence from original training or general chess strength.

Global greedy mate selection remained 109/506 on adjustment and 20/141 on
reserved families. Reserved greedy counts were 10, 29 and 20 at steps 0, 10
and 100 despite improving pair discrimination. No best step was selected.

On seven original, non-KQK controls, mate MAE rose from 0.076913 to 0.634858;
stalemate MAE fell from 1.038370 to 0.698013, but mean margin worsened from
-0.021938 to -0.330662 and greedy mates fell from one to zero. These are known
seeded cases, not an independent generalization benchmark.

### Hypotheses, not established causes

Specialization in KQK and interference with other material configurations are
compatible with these results. Errors on actions outside the trained pairs may
explain persistent global ranking failures. The run does not identify a unique
mechanism, show reproducibility, or justify changing rewards, PER or architecture.

### Historical next question (completed by global ranking)

Which legal non-mating actions outrank the best immediate mate on the 141
reserved KQK positions? Measure max Q(mate) minus max Q(non-mate), alternative
outcome category, legal/mating action counts and global greedy mate rate.
Use the original checkpoint without training. This measures its baseline ranking;
the adjusted weights were not saved, so it cannot inspect post-adjustment rankings.
Full measurements and provenance are in TRAINING_STATUS.md.

## Closing evidence and bounded learning hypothesis

The saved global-ranking log confirms 10/141 greedy mates and mean best-mate
minus best-non-mate Q margin -0.036466. Of 131 preferred alternatives, 122 are
nonterminal and nine are stalemates. These results describe the original
checkpoint, not the unsaved adjusted weights. Predicted Q is not observed return.

The network can fit terminal KQK pairs and transfer some pair discrimination to
reserved families, while global ranking remains weak and non-KQK mate values
can deteriorate. This supports testing a broader training signal; it does not
prove that demonstrations will improve playing strength or isolate a root cause.

Planned hypothesis: human games provide broad decision examples, and mate-in-one,
mate-in-two and mate-in-three puzzles supply targeted tactical examples. A
simplified DQfD-inspired objective can combine existing TD learning with a
legal-action demonstration preference term, retaining the spatial model.
The combined TD/preference update is now implemented and approved (milestone 4.3,
6 December 2026). Approved attempt 1 has now tested this configuration; see below. Offline
bootstrap overestimation, recorded-opponent mismatch, preference/return conflict,
missing TD targets for accepted alternatives and observation aliasing remain risks.

The immediate practical success target is consistently defeating RandomAgent in
predefined balanced full-game evaluation, with baseline comparison and held-out
random-opponent seeds. Report wins separately from draw-weighted score and truncation;
draw-heavy scores do not establish consistent victories. Lower losses and puzzle
accuracy are supporting evidence. Beating RandomAgent would establish this bounded
objective, not strength against competent players or an Elo rating.
Approximately 1200 Elo is a longer-term aspiration, not an inferred rating.
At most three controlled training attempts are allowed before review of the
approach; no open-ended follow-up cycle is implied. Two attempts have run; one remains.

## Demonstration attempt 1 - 6 December 2026

Measured evidence: after 5,000 updates, outright wins rose from 1/100 to 10/100
and from 1/100 to 9/100 in the two fixed balanced seed blocks. Combined losses
fell from 22 to 3 and truncations from 169 to 55, while draws rose from 7 to 123.
The 70-win-per-block target was not reached. The first/last 100-update mean TD
loss fell from 0.114011 to 0.00939721 and preference loss from 0.171179 to 0.105342.
Full measurements and provenance are in TRAINING_STATUS.md.

Interpretation: this configuration improved observed outcomes against RandomAgent,
but primarily shifted play toward draws rather than reliable wins. Lower training
loss does not establish successful game conversion. The single initialization and
two opponent seeds do not establish training-seed reproducibility, general tactical
competence or an Elo rating. No ablation isolates human data, puzzles or the preference
term as the cause. The retained holdout was not evaluated during the training run; the subsequent
evaluation-only measurements below address position selection.

Why wins remain low is unresolved. Existing bootstrap, distribution-mismatch,
incomplete-supervision and generalization risks remain hypotheses, not diagnoses
established by these aggregate results. Joint review should interpret the saved
evidence before choosing any next attempt; no correction or extra training is implied.


## Attempt 1 behavior evidence - 6 December 2026

A new seed-20261206 balanced 100-game block produced 12 wins, no losses, 61 draws
and 27 truncations. Of the draws, 57 were automatic fivefold repetitions, three
stalemates and one insufficient-material ending. Mean final agent material was
+18.13 in draws and +10.00 in truncations; all 88 such games ended materially ahead.
The agent selected mate in 12/266 encountered immediate-mate opportunities (4.51%),
including repeated position visits. Examples show queen/king/knight shuffling while
ahead and missed immediate mates; exact games and measurements are in TRAINING_STATUS.md.

This supports a concrete behavioral description: the model often accumulates material
against RandomAgent but fails to convert, repeatedly returning to positions instead.
The draws here mostly come from automatic repetition, not stalemate or move-count
rules. It does not show that the model intentionally seeks draws, or establish that
material shaping, TD bootstrapping or preference weights caused this behavior.

On 295 existing held-out puzzles, immediate-mate selection across mate-available
recorded solver positions improved from 15/295 to 112/295. On the 151 mateIn1 first
positions it improved from 7/151 to 43/151. First-action accepted selection was
31/103 for mateIn2 and 7/41 for mateIn3. These are position-level results on supplied
lines, not complete puzzle-solving success or verified handling of alternative lines.
Game mate conversion (4.51%) remains much lower than held-out tactical-position mate
selection (37.97%). Different position distributions and repeated game visits prevent
treating these rates as a matched causal comparison; generalization remains a plausible
limitation, not an isolated diagnosis. Holdout identity separation does not eliminate
transpositions or shared source games.

The result narrows joint review toward failure to choose available mates and to
convert material advantages, while preserving uncertainty about the learning cause.
No algorithm change, additional training or attempt-2 protocol follows automatically.
Both remaining training attempts are intact.

## Demonstration attempt 2 comparison - 6 December 2026

The approved hypothesis was that demonstration preferences needed greater relative
influence. Attempt 2 changed only preference_weight from 0.1 to 1.0, using fresh
seed-42 initialization, identical data/splits and 5,000 updates. Original evaluation
wins increased from 10/100 and 9/100 to 15/100 and 10/100, still far below 70 in each.
On the repeated seed-20261206 behavior block, wins instead fell from 12 to 8,
draws rose from 61 to 80, and truncations fell from 27 to 10. Fivefold draws rose
from 57 to 70 and stalemates from 3 to 10. Mean final material rose from +16.11 to
+22.10, while encountered immediate-mate selection fell from 12/266 to 8/345.

Held-out tactical selection improved: accepted first actions were 54/151, 38/103
and 14/41 by mate length, versus 43/151, 31/103 and 7/41. Across all recorded
mate-available positions, mating selection rose from 112/295 to 127/295. Final
100-update unweighted preference loss fell from 0.105342 to 0.100619; TD loss was
0.00989787 versus 0.00939721. Detailed counts and artifacts are in TRAINING_STATUS.md.

Interpretation: greater preference influence improved this fixed tactical-position
measurement, but did not solve conversion or demonstrate consistently better
full-game outcomes. Material accumulation, repetition and missed available mates
remain prominent. These are measurements, not proof of intentional draw seeking or
a unique causal defect in TD learning. Evaluation policies visit different positions;
same opponent seeds do not make those positions a matched sample. One training seed
and three evaluation blocks cannot establish general strength or a reliable causal
estimate. Supplied-line selection is not complete puzzle-solving accuracy.

The 821.49 s training duration includes an unexplained 164.83 s interval; do not
attribute the runtime difference to preference weighting without evidence. No
algorithm, reward, architecture, dataset or runner changes were made. One controlled
attempt remains, reserved for joint review; no third run or correction is authorized.
