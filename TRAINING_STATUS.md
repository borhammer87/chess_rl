# TRAINING STATUS

## Purpose

This document preserves the concise experimental history of the project's
training pipelines.

It records significant completed training runs and their measured results.

It does not determine why an experiment behaved as it did.

For interpretation, active hypotheses and diagnostic conclusions, see
`DIAGNOSTICS.md`.

For the current repository snapshot and immediate next task, see
`CURRENT_STATE.md`.

---

## CPU/CUDA State-Action spatial smoke comparison (October 2026)

Both runs used 10 episodes, spatial architecture, `bootstrap_truncation=True`,
150 maximum learner steps, batch size 32, minimum replay 1,000, target update
frequency 10 and the same configured seeds. The GPU was an NVIDIA GeForce
RTX 4060 Laptop GPU running PyTorch 2.11.0+cu130.

| Measurement | CPU | CUDA |
| --- | ---: | ---: |
| Training time | 9.67 s | 4.13 s |
| Neural update time | 9.07 s | 3.61 s |
| Neural updates | 377 | 350 |
| Time per neural update | 24.1 ms | 10.3 ms |
| Replay transitions | 1,376 | 1,349 |
| Final epsilon | 0.9851 | 0.9851 |
| Final balanced greedy score (40 games) | 0.350 | 0.275 |

The measured total-time ratio is approximately 2.34× and the per-update
ratio approximately 2.33× in favor of CUDA. Different trajectories and update
counts make these indicative performance measurements, not a strict
equal-work benchmark. Both runs performed actual neural optimization; no
conclusion about chess-playing strength follows from 10 episodes. The
preceding 2-episode CUDA smoke run had only 300 replay transitions and
therefore zero neural updates (minimum replay size: 1,000).

---

## Original DQN pipeline

The original fixed-output DQN training path reached a complete working training
pipeline including:

- replay-based optimization;
- target-network synchronization;
- epsilon decay after successful updates;
- multi-episode training;
- episode metrics and training summaries;
- evaluation against `RandomAgent`;
- checkpoint support;
- self-play infrastructure.

Diagnostic work on this path showed that successful optimization alone did not
establish reliable greedy chess performance.

The original DQN remains part of the repository and provides the established
production/self-play path.

---

## State-Action DQN introduction

The State-Action DQN was introduced as an experimental parallel architecture.

Instead of predicting Q-values for the complete fixed action space, it evaluates
state/action pairs and scores legal actions directly.

The architecture is currently exercised through:

`scripts/run_state_action_probe.py`

The probe is intentionally separate from the main self-play workflow while the
learning behavior is being validated.

---

## Reproducible State-Action probe configuration

The current controlled CPU probe uses:

- 100 training episodes;
- 40 initial greedy evaluation games;
- 40 final greedy evaluation games;
- maximum 150 learner decisions per episode;
- batch size 32;
- minimum replay size 1000;
- target-network update frequency 10;
- fixed initialization, training and evaluation seeds.

Unless an experiment explicitly states otherwise, the baseline includes:

- `gamma = 0.99`;
- truncation penalty `-0.1`.

---

## 100-episode baseline

### Initial greedy evaluation

Across 40 balanced games against `RandomAgent`:

- wins: 0;
- draws: 0;
- losses: 10;
- truncated: 30;
- score: 0.000.

Initial truncated-position material diagnostics:

- average total material: 20.2;
- average learner material balance: approximately -6.27;
- average absolute material balance: approximately 9.13.

### Training

Across 100 training episodes:

- wins: 7;
- draws: 11;
- losses: 4;
- truncated: 78;
- average plies: 278.11;
- average reward: -0.1064;
- average loss: approximately 0.00035667;
- final epsilon: approximately 0.6274;
- final replay size: 10,000.

### Final greedy evaluation

Across 40 balanced games against `RandomAgent`:

- wins: 2;
- draws: 5;
- losses: 4;
- truncated: 29;
- score: 0.113.

Final truncated-position material diagnostics:

- average total material: approximately 10.83;
- average learner material balance: approximately -2.62;
- average absolute material balance: approximately 6.28.

---

## 500-episode State-Action probe

A longer 500-episode CPU probe produced:

### Training

- wins: 46;
- draws: 70;
- losses: 25;
- truncated: 359;
- average plies: 274.44;
- average reward: -0.0895;
- average loss: approximately 0.00052025;
- final epsilon: 0.1000;
- replay size: 10,000.

### Final greedy evaluation

Across 40 balanced games against `RandomAgent`:

- wins: 3;
- draws: 3;
- losses: 2;
- truncated: 32;
- score: 0.113.

The longer run therefore did not produce a higher balanced RandomAgent score
than the reproducible 100-episode baseline.

Interpretation of this result belongs in `DIAGNOSTICS.md`.

---

## Controlled gamma experiment

A controlled 100-episode experiment changed:

`gamma: 0.99 -> 0.995`

while retaining the other baseline settings.

### Training

- wins: 7;
- draws: 12;
- losses: 7;
- truncated: 74;
- average plies: 275.54;
- average reward: -0.1412;
- average loss: approximately 0.00039254;
- final epsilon: approximately 0.6274.

### Final greedy evaluation

- wins: 3;
- draws: 2;
- losses: 4;
- truncated: 31;
- score: 0.100.

The baseline `gamma = 0.99` was restored after the experiment.

---

## Controlled truncation-penalty experiment

A controlled 100-episode experiment changed:

`TRUNCATION_PENALTY: -0.1 -> -0.2`

while retaining the baseline `gamma = 0.99`.

### Training

- wins: 3;
- draws: 11;
- losses: 9;
- truncated: 77;
- average plies: 277.99;
- average reward: -0.2831;
- average loss: approximately 0.00042269;
- final epsilon: approximately 0.6274;
- replay size: 10,000.

### Final greedy evaluation

- wins: 4;
- draws: 3;
- losses: 3;
- truncated: 30;
- score: 0.138.

The truncation penalty was restored to `-0.1` after the experiment.

Because the reward function itself changed, average reward from this experiment
must not be directly compared with baseline average reward as a measure of
policy quality.

---

## Baseline replay learning-signal diagnostics

The reproducible 10,000-transition baseline replay contained:

- non-terminal transitions: 9,927;
- terminal (`done=True`) transitions: 73.

Whole replay:

- reward mean: approximately -0.000736;
- reward standard deviation: approximately 0.03681;
- Bellman-target mean: approximately 0.35914;
- Bellman-target standard deviation: approximately 0.08710;
- selected-Q mean: approximately 0.34914;
- selected-Q standard deviation: approximately 0.07730;
- mean absolute TD error: approximately 0.02034.

Non-terminal transitions:

- reward mean: approximately -0.000492;
- Bellman-target mean: approximately 0.36203;
- selected-Q mean: approximately 0.35172;
- mean absolute TD error: approximately 0.02005.

Terminal transitions:

- reward / target mean: approximately -0.03397;
- selected-Q mean: approximately -0.00274;
- mean absolute TD error: approximately 0.05903.

---

## Baseline PER diagnostics

For the same reproducible 10,000-transition replay:

- terminal (`done=True`) replay share: 0.007300;
- terminal PER probability share: 0.019182;
- aggregate terminal oversampling factor: approximately 2.628x.

Priority statistics:

- terminal mean priority: 0.049633;
- terminal median priority: 0.017887;
- non-terminal mean priority: 0.007798;
- non-terminal median priority: 0.004111.


These aggregate measurements combine real chess endings and artificial
truncations. The category-resolved measurement below uses external labels in
the diagnostic probe; `Transition` itself remains unchanged.


---


## Baseline PER categories (100-episode diagnostic rerun)

The reproducible rerun took 132.86 seconds and retained 10,000 transitions,
including 73 with `done=True`. Episode outcomes and final greedy evaluation
matched the baseline: training 7/11/4/78 (win/draw/loss/truncated), final
greedy 2/5/4/29, score 0.113.

| Category | Count | Replay share | Mean priority | Median priority | PER share | Factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Truncated | 54 | 0.005400 | 0.059052 | 0.018387 | 0.015488 | 2.868x |
| Win | 6 | 0.000600 | 0.031964 | 0.032367 | 0.001615 | 2.691x |
| Loss | 3 | 0.000300 | 0.042702 | 0.034406 | 0.000928 | 3.093x |
| Draw | 10 | 0.001000 | 0.011450 | 0.002838 | 0.001152 | 1.152x |

These are probabilities for the final replay, not observed counts of sampled
training transitions. Category shares sum to the aggregate PER share within
rounding tolerance.

---
## Observed PER sampling during training

A reproducible 100-episode baseline rerun recorded actual PER
selections during optimization, including repeated selections
and transitions subsequently evicted from replay.

- Total selections: 412,416.
- Non-terminal: 406,265 (98.5085%).
- Artificial truncation: 4,686 (1.1362%).
- Win: 482 (0.1169%).
- Loss: 443 (0.1074%).
- Draw: 540 (0.1309%).

Wins and losses together accounted for 925 selections,
approximately 0.2243% of all selections.

The run retained the baseline training outcomes:
7 wins, 11 draws, 4 losses and 78 truncations.

Final greedy evaluation remained:
2 wins, 5 draws, 4 losses and 29 truncations,
with balanced score 0.113.

The run took 189.70 seconds.

These are accumulated selection counts, not unique transitions,
distinct optimization batches or importance-weighted gradient
contributions.

## Baseline replay diversity

The final 10,000-transition training replay contained:

- 1,685 unique action IDs;
- 9,910 unique encoded states;
- 9,977 unique encoded-state/action pairs;
- 90 repeated encoded states;
- 23 repeated encoded-state/action pairs.

Action concentration:

- top 10 action IDs: 0.036;
- top 25: 0.077;
- top 50: 0.135.

---

## Final-policy diagnostic game

The reproducible final-policy diagnostic trajectory reached the artificial
horizon after:

- 300 total plies;
- 150 learner transitions.

It contained:

- 149 non-terminal transitions;
- 1 terminal artificial-truncation transition;
- 105 unique action IDs;
- 149 unique encoded states;
- 149 unique encoded-state/action pairs.

For the final artificial-truncation transition:

- reward: -0.100000;
- Bellman target: -0.100000;
- selected Q-value: 0.284372;
- absolute TD error: 0.384372.

The reconstructed greedy decisions matched all 150 recorded learner moves.

The trajectory contained many small top-two legal-action Q gaps, while some
positions showed substantially stronger preferences.

Two queen-promotion decisions produced top-two gaps of approximately:

- 0.06317;
- 0.03497.

---

## Controlled artificial-truncation bootstrapping experiment

A controlled 100-episode State-Action CPU probe enabled
`bootstrap_truncation=True`, preserving the baseline gamma,
truncation penalty, training horizon and PER configuration.

### Training

- wins: 8;
- draws: 13;
- losses: 3;
- truncated: 76;
- average plies: 272.83;
- average reward: -0.0927;
- average loss: approximately 0.00028734;
- final epsilon: approximately 0.6274;
- final replay size: 10,000;
- execution time: 159.45 seconds.

### Final greedy evaluation

Across 40 balanced games against RandomAgent:

- wins: 3;
- draws: 3;
- losses: 4;
- truncated: 30;
- score: 0.113.

The baseline also scored 0.113, with 29 truncated games.
No greedy-performance improvement was demonstrated.

### Replay diagnostics

- Bellman-terminal transitions: 21;
- non-terminal transitions: 9,979;
- separately labelled artificial truncations: 54;
- observed PER selections: 403,968;
- observed artificial-truncation selections: 3,139.

Artificial truncations remain identifiable in outcome-category
diagnostics despite being non-terminal for Bellman.

The diagnostic game in this run was recorded before propagation
of the bootstrapping option to greedy diagnostic-game recording.
Its final-truncation TD target therefore used the previous
terminal semantics. The code was subsequently corrected and
tested, but no updated diagnostic-game TD result has yet
been measured.

## Historical experimental status (before demonstration training)

The baseline configuration has been restored after the controlled gamma and
truncation-penalty experiments.

No current result establishes reliable greedy State-Action DQN chess play.

The project remains in diagnostic validation before larger-scale training or
State-Action self-play integration.

For the active hypothesis tree and next diagnostic question, see
`DIAGNOSTICS.md`.


---

## Controlled one-step capture-learning probes

The experimental `scripts/run_capture_learning_probe.py` tests whether the
State-Action network can prefer a knight capture of a rook over a pawn.
Both candidate moves are legal captures; each produces a terminal one-step
transition with a material reward (rook `0.05`, pawn `0.01`).
The network is evaluated on held-out positions and trained using the existing
`StateActionDQNAgent.train_step()` path. The runs below used seed `42` and
50 training updates on the complete fixed training set.

| Measurement | Initial 100 train / 40 eval | Expanded 300 train / 100 eval |
| --- | ---: | ---: |
| Initial training accuracy | 48.0% | 50.7% |
| Final training accuracy | 76.0% | 64.3% |
| Initial evaluation accuracy | 57.5% | 52.0% |
| Final evaluation accuracy | 60.0% | 50.0% |
| First training loss | 0.014887 | 0.016685 |
| Final training loss | 0.000274 | 0.000357 |
| Final training mean correct-minus-incorrect Q gap | +0.013290 | +0.004421 |
| Final evaluation mean Q gap | +0.007471 | +0.000597 |
| Final training Q error rate | 24.0% | 35.7% |
| Final evaluation Q error rate | 40.0% | 50.0% |

The position generator was expanded to support at least 400 distinct valid
positions by increasing the possible king placements. Thus the two runs
used different generators and evaluation sets; they do not isolate the
effect of training-set size. Increasing the training set also increases
the number of transitions per update (200 versus 600).

These experiments establish that training loss can decrease sharply without
reliable held-out capture selection. They do not establish a root cause.

---

## Five-seed spatial capture A/B comparison (October 2026)

The repository's `run_spatial_multiseed()` compares original State-Action
DQN with the experimental destination-feature variant. For each seed
`42`–`46`, both use the same 300 training and 100 held-out positions and
50 training updates. All capture transitions are terminal.

| Seed | Original eval accuracy | Spatial eval accuracy |
| --- | ---: | ---: |
| 42 | 50% | 99% |
| 43 | 47% | 100% |
| 44 | 53% | 100% |
| 45 | 53% | 98% |
| 46 | 48% | 100% |

Across seeds: original mean initial evaluation `51.0%`, final `50.2% ± 2.8`
percentage points; spatial mean initial evaluation `52.4%`, final
`99.4% ± 0.9` percentage points (sample standard deviations).
Spatial was more accurate in all five runs. Mean final held-out Q gap:
original `-0.00001`, spatial `+0.03964`; target reward gap `0.04`.
These are controlled one-step capture results, not full-game evaluation.

## Spatial State-Action full-game CPU probe — 100 episodes (October 2026)

Configuration from `scripts/run_state_action_probe.py`: `spatial=True`,
100 training episodes, 20 evaluation games per color before and after,
150 maximum learner decisions per episode, batch size 32, minimum replay
size 1,000, target synchronization every 10 episodes,
`bootstrap_truncation=True`, replay capacity 10,000. Fixed seeds:
initialization 12345, evaluation 54321, training 67890.

| Metric | Initial greedy | Final greedy |
| --- | ---: | ---: |
| Wins | 0 | 8 |
| Draws | 1 | 27 |
| Losses | 11 | 1 |
| Truncated | 28 | 4 |
| Balanced score | 0.0125 | 0.5375 |

Training outcomes: 11 wins, 29 draws, 4 losses, 56 truncated; average
251.91 plies; average reward 0.0134; average loss 0.00039624;
final epsilon 0.6274; replay 10,000; time 340.30 seconds (3.40 s/episode).
Final replay: 10,000 transitions, 9,961 non-terminal and 39 Bellman-terminal;
mean absolute TD error 0.026979; 370,752 observed PER selections.

The final diagnostic game reached 300 plies and exhibited repeated move
sequences. The large within-run improvement is encouraging but remains
single-seed evidence against a weak benchmark. Unlike the original baseline,
this run enabled truncation bootstrapping; it is not a controlled
architecture-only comparison.

## State-Action CUDA checkpoint resume validation — October 2026

A spatial State-Action probe was run for 25 episodes and subsequently resumed for 25 additional episodes using `--resume` and the saved `episode_25.pt` checkpoint.

Configuration: CUDA, spatial architecture, 150 maximum learner steps, batch size 32, minimum replay size 1,000, target synchronization every 10 episodes, replay capacity 10,000 and `bootstrap_truncation=True`.

The resumed execution successfully saved `episode_50.pt` in the original run directory and completed training and final diagnostics.


## Mate-in-one learning experiments — October 2026

### Initial four-position experiment

A small diagnostic used four predefined mate-in-one positions.

Training on all four positions improved greedy mate selection from
1/4 to 3/4. The training loss decreased from approximately 0.954
to 0.000108.

In a separate held-out experiment, the agent trained on three
positions and was evaluated on a fourth:

- Training accuracy: 1/3 -> 3/3.
- Held-out accuracy: 0/1 -> 0/1.
- Held-out mean mate Q advantage: -0.2656 -> -0.6738.
- Training loss: approximately 0.837 -> 0.000076.

The experiment demonstrated fitting of the small training set,
but no successful generalization to the held-out position.

### Agent-selected mate-in-one training

A larger experiment used reproducibly generated king-and-queen
versus king (KQK) positions with an immediate checkmate available.

The agent selected legal actions using epsilon-greedy exploration.
Each selected move was executed and stored as a terminal one-step
transition:

- Checkmate: reward +1.
- Any other move: reward 0.

The experiment used 1,000 training positions, 200 disjoint held-out
positions, seed 12345, batch size 32 and CUDA.

Training was performed after every 32 attempts. Each run started
with a newly initialized agent.

| Rounds | Attempts | Train accuracy | Test accuracy | Test mean mate Q advantage |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 7.6% | 4.5% | -0.1160 |
| 5 | 5,000 | 22.2% | 14.5% | -0.0878 |
| 20 | 20,000 | 71.9% | 64.0% | +0.1001 |
| 50 | 50,000 | 90.4% | 83.5% | +0.2951 |

Additional results:

| Metric | 5 rounds | 20 rounds | 50 rounds |
| --- | ---: | ---: | ---: |
| Successful training attempts | 483 | 6,977 | 29,889 |
| Attempt success rate | 9.7% | 34.9% | 59.8% |
| Final replay size | 5,000 | 10,000 | 10,000 |
| Final epsilon | 0.4575 | 0.1000 | 0.1000 |
| First training loss | 0.035328 | 0.035328 | 0.035328 |
| Final training loss | 0.103377 | 0.046998 | 0.012362 |

The 50-round run achieved 167/200 correct greedy mate selections
on held-out positions.

These results demonstrate substantial learning and generalization
within the generated KQK position distribution.

They do not establish performance on other material configurations,
general chess-playing strength, or robustness across independent seeds.


### Resumed training segment

- Additional episodes: 25
- Training time: 26.50 seconds (1.06 seconds per episode)
- Outcomes: 3 wins, 4 draws, 1 loss, 17 truncations
- Average reward: 0.0147
- Average loss: 0.00033706
- Final epsilon: 0.8061
- Final replay size: 6,602 transitions

### Greedy evaluation of the restored and updated agent

| Metric | Before resumed training | After resumed training |
| --- | ---: | ---: |
| Wins | 1 | 6 |
| Draws | 18 | 30 |
| Losses | 2 | 0 |
| Truncated | 19 | 4 |
| Balanced score | 0.250 | 0.525 |
| Mate-in-one accuracy | 0/4 | 0/4 |

Both greedy evaluations used 40 games, balanced between White and Black.

The final diagnostic game ended in stalemate after 141 plies. The agent achieved substantial material advantage and promoted a pawn, but failed to convert the position into a win. Repeated rook moves were observed.

### Scope of validation

This experiment demonstrates successful practical checkpoint continuation with accumulated replay state, epsilon and episode numbering. It does not establish exact numerical equivalence with uninterrupted 50-episode training or statistically reliable improvement in chess strength.


---

## Mate replay seeding and full-game evaluation — November 2026

### Experimental setup

A newly initialized spatial State-Action DQN was trained against
RandomAgent for 50 episodes on CUDA.

Unlike the earlier mate fine-tuning experiment, this run did not
pretrain the network on mate positions. Instead, the replay buffer
was initialized with verified mate-in-one transitions before
ordinary full-game training began.

Configuration:

- Architecture: spatial State-Action DQN.
- Training episodes: 50.
- Maximum learner decisions per episode: 150.
- Batch size: 32.
- Minimum replay size: 1,000.
- Replay capacity: 10,000.
- Target synchronization: every 10 episodes.
- Truncation bootstrapping: enabled.
- Initialization seed: 12345.
- Evaluation seed: 54321.
- Training seed: 67890.
- Initial mate positions: 199 unique positions.
- Initial mate transitions: 295.
- No fixed mate sampling quota.

Checkpoint:

`checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt`

### Training results

| Metric | Result |
| --- | ---: |
| Wins | 6 |
| Draws | 6 |
| Losses | 1 |
| Truncated | 37 |
| Average plies | 278.04 |
| Average reward | -0.0135 |
| Average loss | 0.00160964 |
| Final epsilon | 0.7981 |
| Final replay size | 7,238 |
| Training time | 43.93 seconds |

Final replay diagnostics:

- Non-terminal Bellman transitions: 6,930.
- Terminal Bellman transitions: 308.
- Observed PER selections: 199,648.
- Observed selections labelled as wins: 20,096 (10.07%).

The 10.07% figure is an observed sampling share, not an
enforced mate sampling quota. It must not be interpreted as
the percentage of sampled mate-in-one examples.

### Final greedy evaluation

Across 40 balanced games against RandomAgent:

| Metric | Initial | Final |
| --- | ---: | ---: |
| Wins | 0 | 3 |
| Draws | 1 | 24 |
| Losses | 11 | 0 |
| Truncated | 28 | 13 |
| Balanced score | 0.0125 | 0.375 |

The four predefined mate-in-one probe positions yielded:

- Before training: 1/4 correct (25%).
- After training: 0/4 correct (0%).

### Independent 50-game mate audit

A separate greedy evaluation saved 50 PGN games, alternating
the DQN's color.

Only positions where the DQN was to move were counted as
mate-in-one opportunities.

- Mate opportunities: 121.
- Converted: 2.
- Missed: 119.
- Conversion rate: 1.65%.

The agent repeatedly missed available checkmates and continued
playing, including positions with substantial material advantage.

### Seeded versus encountered position diagnosis

The final checkpoint was evaluated on the original seed CSV
and on unique DQN-to-move mate positions from the 50 PGN games.

| Metric | Seeded positions | Game positions |
| --- | ---: | ---: |
| Unique mate positions | 199 | 89 |
| Correct mate selections | 29 | 2 |
| Accuracy | 14.57% | 2.25% |
| Mean mate Q advantage | -0.035213 | -0.053080 |

Positions were deduplicated by piece placement, side to move,
castling rights and en-passant square, ignoring move counters.

The 89 game positions have not been established as disjoint
from the 199 seeded positions.

### Experimental conclusion

Replay seeding did not produce reliable mate-in-one selection
after 50 episodes. Accuracy remained low even on the seeded
positions, and mean mate Q advantage was negative in both sets.

The experiment does not isolate the effect of replay seeding:
a matched 50-episode unseeded control is still needed.

No reward or replay-sampling modification was introduced
as a consequence of these measurements.

## Mate replay and Bellman diagnostics — November 2026

Reference checkpoint:

`checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt`

Explicit diagnostic discount factor: gamma=0.99.

### Final replay content matching

The final replay contained 7,238 transitions.

Matching generated mate transitions by complete encoded content produced:

| Measurement | Result |
| --- | ---: |
| Unique seeded positions | 199 |
| Generated mate transitions | 295 |
| Matched generated transitions | 295 |
| Distinct compatible replay transitions | 295 |
| Compatible terminal wins | 295 |
| Other win-labelled transitions | 6 |
| Total win-labelled transitions | 301 |
| Compatible share of win-labelled transitions | 98.01% |

Two duplicate-content groups were found elsewhere in the replay, with no ambiguous matching of the generated examples.

Compatibility is not proof of original transition provenance.

### Replay Q and TD measurements

| Category | N | Mean Q | Mean target | Mean signed TD | Mean absolute TD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compatible seeded mates | 295 | 0.950013 | 1.000000 | +0.049987 | 0.063679 |
| Other wins | 6 | 0.974895 | 1.013333 | +0.038439 | 0.044325 |
| Draws | 6 | 0.015330 | -0.023333 | -0.038663 | 0.051669 |
| Losses | 1 | -0.944042 | -1.110000 | -0.165958 | 0.165958 |
| Truncated | 37 | 0.305980 | 0.297198 | -0.008782 | 0.028827 |
| Non-terminal | 6,893 | 0.464574 | 0.504828 | +0.040254 | 0.047123 |

Signed TD = target - Q.

### Mate-selection and alternative-action measurements

| Measurement | Seeded | Games |
| --- | ---: | ---: |
| Analyzed mate positions | 199 | 89 |
| Mate selected | 29 | 2 |
| Mean maximum mate Q | 0.948442 | 0.749945 |
| Mean best alternative Q | 0.983655 | 0.803025 |
| Mean mate Q advantage | -0.035213 | -0.053080 |
| Non-terminal alternatives | 192 | 89 |
| Non-terminal alternative target > +1 | 42 | 3 |
| Non-terminal alternative Q > target | 169 | 62 |
| Non-terminal Q alternative > Q mate, target < +1 | 123 | 84 |

Seven seeded alternatives ended immediately in draws, with mean Q 1.038372 and expected terminal target zero.

### Expected Bellman target decomposition

| Measurement | Seeded | Games |
| --- | ---: | ---: |
| Non-terminal alternatives | 192 | 89 |
| Mean expected immediate reward | -0.006769 | -0.002120 |
| Minimum expected immediate reward | -0.090500 | -0.080500 |
| Maximum expected immediate reward | +0.106470 | +0.049000 |
| Positive / negative / zero expected rewards | 31 / 161 / 0 | 13 / 76 / 0 |
| Mean discounted bootstrap | 0.922099 | 0.780474 |
| Bootstrap minimum | 0.661515 | 0.529685 |
| Bootstrap maximum | 1.154014 | 1.036922 |
| Mean expected Bellman target | 0.915331 | 0.778354 |
| Expected target > +1 | 42 | 3 |
| Positive immediate reward necessary to cross +1 | 3 | 0 |

Validation:

- 199 seeded and 89 game positions retained.
- Original Q fields unchanged.
- Maximum difference from previous Bellman targets: 0.
- Maximum target decomposition error: approximately 5.55e-16.

The expected target is based on uniform RandomAgent replies and target-network estimates. It is not an observed return.

The CSV does not independently certify checkpoint identity.

### Diagnostic artifacts

- `diagnostics/mate_q_detail.csv`
- `diagnostics/mate_bellman_detail_0.csv`
- `diagnostics/mate_bellman_components_0.csv`

See `DIAGNOSTICS.md` for interpretation and remaining hypotheses.

## Controlled KQK mate/stalemate adjustment - November 2026

Executed on 14 November 2026, CPU, using an independent copy of
`checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt`.
SHA-256 before and after execution:
`1F9FA5542584747A29DD6FA202CA0AA7C7C4A81B44BF3CD20679E02277A8F63C`.

Configuration: 1,000 candidates, seed 12345, 647 valid pairs; 506 adjustment
positions (146 families; 239 White / 267 Black), 141 evaluation positions
(36 families; 74 White / 67 Black), and seven original diagnostic controls
(2 White / 5 Black; families not applicable). KQK families are disjoint under
board symmetries and attacker/defender roles; this does not establish
independence from original checkpoint training.

The full deterministic balanced batch contained 1,012 terminal transitions,
mate +1 and stalemate 0. Exactly 100 updates reused StateActionDQNAgent.train_step
and the saved Adam state, with gamma=0.99 and no terminal bootstrap. Replay and
checkpoint RNG were not restored. Evaluation never selected or stopped updates.
No adjusted weights were saved, and the original checkpoint was unchanged.

Q values below refer to the fixed actions, not the maximum over all mates.
MAE targets are +1 for mate and 0 for stalemate.

| Set | Step | Mean Qmate | Mean Qstalemate | Mate MAE | Stalemate MAE | Mean margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adjustment | 0 | 0.411889 | 0.409056 | 0.588111 | 0.409056 | 0.002833 |
| evaluation | 0 | 0.403473 | 0.396734 | 0.596527 | 0.396734 | 0.006739 |
| diagnostic_control | 0 | 1.016432 | 1.038370 | 0.076913 | 1.038370 | -0.021938 |
| adjustment | 10 | 0.734143 | 0.261893 | 0.300852 | 0.273887 | 0.472251 |
| evaluation | 10 | 0.697751 | 0.307283 | 0.334680 | 0.321448 | 0.390468 |
| diagnostic_control | 10 | 0.538612 | 0.862205 | 0.501413 | 0.862205 | -0.323593 |
| adjustment | 100 | 0.998820 | -0.001232 | 0.001578 | 0.001633 | 1.000052 |
| evaluation | 100 | 0.887986 | 0.137742 | 0.194324 | 0.211573 | 0.750244 |
| diagnostic_control | 100 | 0.365142 | 0.695804 | 0.634858 | 0.698013 | -0.330662 |

| Set | Step | Positive margin N (%) | Negative margin N (%) | Zero N (%) | Greedy mate N (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| adjustment | 0 | 275 (54.347826%) | 231 (45.652174%) | 0 (0.000000%) | 30 (5.928854%) |
| evaluation | 0 | 80 (56.737589%) | 61 (43.262411%) | 0 (0.000000%) | 10 (7.092199%) |
| diagnostic_control | 0 | 1 (14.285714%) | 6 (85.714286%) | 0 (0.000000%) | 1 (14.285714%) |
| adjustment | 10 | 447 (88.339921%) | 59 (11.660079%) | 0 (0.000000%) | 97 (19.169960%) |
| evaluation | 10 | 113 (80.141844%) | 28 (19.858156%) | 0 (0.000000%) | 29 (20.567376%) |
| diagnostic_control | 10 | 3 (42.857143%) | 4 (57.142857%) | 0 (0.000000%) | 0 (0.000000%) |
| adjustment | 100 | 506 (100.000000%) | 0 (0.000000%) | 0 (0.000000%) | 109 (21.541502%) |
| evaluation | 100 | 138 (97.872340%) | 3 (2.127660%) | 0 (0.000000%) | 20 (14.184397%) |
| diagnostic_control | 100 | 3 (42.857143%) | 4 (57.142857%) | 0 (0.000000%) | 0 (0.000000%) |

Step 0 reproduces the previous KQK baseline to six decimals. Compared with the
original diagnostic CSV, the seven controls show maximum differences of about
2.30e-5 for mate Q and 2.37e-5 for stalemate Q against printed step-0 values;
the cause has not been isolated. Initial margin signs are unchanged.

Complete output, including all 21 individual control measurements:
[local execution log](diagnostics/mate_draw_controlled_100_20261114.log).
The log exists locally but is ignored by Git through `.gitignore` (`*.log`).
Its inclusion in the current project ZIP could not be verified because that ZIP
was not available in the inspected local locations. The log was not regenerated.

Pair discrimination improved on adjustment and reserved KQK families, while
global greedy mate selection remained much lower. Control mate MAE deteriorated
from 0.076913 to 0.634858. This single run does not establish general chess
strength or cross-seed reproducibility; see DIAGNOSTICS.md for interpretation.

## Global legal-action ranking - 15 November 2026 (completed)

Verified from the existing [execution log](diagnostics/mate_global_ranking_20261115.log),
without rerunning inference. One CPU evaluation used the original
`checkpoints/state_action_probe/20261101-004640-a9ba49be/episode_50.pt`, 1,000
candidates, seed 12345, and the same 506 adjustment / 141 reserved split.
Only the 141 reserved positions were evaluated. The log retains 141 distinct FENs.

| Measurement | Result |
| --- | ---: |
| Mean max-Q(mate) minus max-Q(non-mate) | -0.036466 |
| Positive / negative / zero margins | 10 / 131 / 0 |
| Global greedy mate | 10/141 (7.092199%) |
| Best non-mate alternatives: nonterminal / stalemate / other terminal | 131 / 10 / 0 |
| Alternatives outranking the best mate: nonterminal / stalemate / other | 122 / 9 / 0 |

These maxima differ from fixed-pair Q measurements. The greedy rate matches the
original baseline. No training or weight saving occurred. The execution report
recorded equal before/after checkpoint SHA-256:
`1F9FA5542584747A29DD6FA202CA0AA7C7C4A81B44BF3CD20679E02277A8F63C`.
The log itself does not embed this hash; equality is recorded execution evidence,
not a fresh hash verification in this documentation review.

### Evidence and verification limits

The two local November logs were read to check ranking and 100-update KQK
measurements. Both are ignored by Git (`*.log`); inclusion in an external ZIP
is not established. Earlier numerical experiments remain historical documented
results; they were not independently revalidated against original raw outputs
in this review. This includes the four-position fitting experiment, 83.5% KQK
held-out accuracy, earlier full-game probes and replay-seeding experiments.
They are preserved as reported evidence, not new verified measurements.

Narrow mate learning did not establish general playing strength: four-position
fitting did not solve its held-out case; the 50-round KQK result concerns its
synthetic distribution; replay seeding still yielded 29/199 seeded and 2/89 game
mate selections. The logged terminal-pair adjustment fitted its examples but
reserved global greedy remained 20/141 and original-control mate MAE worsened
to 0.634858. No adjusted weights were saved, so their rankings cannot be recovered.

The completed reward extraction was reported passing 74 specific tests
and 551 full-suite tests. The helper and regression tests exist in source;
these counts are prior execution reports, not a fresh test run or training result.
At this historical diagnostic boundary, no demonstration-assisted training results
or established Elo rating existed; attempt 1 is recorded below.

## Demonstration training attempt 1 of 3 - 6 December 2026

Approved fixed-budget run completed successfully (exit code 0), using the existing
runner without changes to learning, architecture, rewards, datasets or orchestration.
The predefined target was at least 70 outright wins in EACH independently seeded
100-game balanced evaluation block. **Target not met:** final wins were 10 and 9,
versus 1 and 1 initially. One of the maximum three controlled training attempts
has been used; no second attempt or corrective optimization was performed.

### Configuration and provenance

- Fresh Spatial State-Action DQN, initialization/sampling seed 42, CUDA on NVIDIA
  GeForce RTX 4060 Laptop GPU, PyTorch 2.11.0+cu130.
- 5,000 updates, batch size 32: 160,000 sampled records with replacement; expected
  human/puzzle proportions 75%/25%, uniform records within each source.
- Adam learning rate 0.0001, gamma 0.99, margin 0.1, preference weight 0.1;
  target synchronization every 250 updates (20 synchronizations), logs every 100.
- Local inputs: `data/local/human.pgn` and `puzzles.csv`.
  300 human games (both ratings >=1600; 289 rapid, 11 classical), and 3,000 puzzles
  (1,500 mateIn1, 1,000 mateIn2, 500 mateIn3). See CURRENT_STATE.md for selection.
- Seed-42 whole-item holdout fraction 0.1; max 300 games / 3,000 puzzles and 30,000
  records per source. Human training/holdout records 19,868/1,585; puzzle records
  4,520/480. Total 24,388 training and 2,065 held-out records. No rejects, duplicates
  or empty items in these filtered inputs. Accepted actions prepared once.
- SHA-256 verified against the selection manifest before execution and unchanged
  afterward: human `67fee19688dffef74dda4cb937124623745016ac04da50901af9e1e09bf48f7a`;
  puzzles `967491a232b32eac2f012ccfddc7de43926a89e7b3523fa6717b2245f639ad4c`.
- Greedy evaluation seeds 54321 and 98765, each 50 White then 50 Black games;
  maximum 150 learner decisions per game. Same seed blocks before/after, with no
  evaluation training. Changed policies can still produce different trajectories.
- Source baseline: local v0.9.5 commit `f587175`, plus the approved uncommitted runner
  and tests. The exact executed command is retained in README.md; checkpoint metadata
  includes every argument, source/split manifest and aggregate evaluation results.

### Timing and loss measurements

Training-only duration: **572.8301 seconds (9 min 32.83 s)**, **8.7286 updates/s**,
**279.3149 sampled records/s**. Preparation took 9.3919 s. Initial seed evaluations
were 19.9844 s and 19.3318 s; final evaluations 13.4284 s and 14.0753 s.
Original process wall time was 653.0157 s (10 min 53.02 s), including startup,
preparation, evaluations and saves. It ran from 01:35:23 to 01:46:16 CET.
Read-only color reproduction afterward is excluded from all original run timings.

Losses below are pre-update batch losses averaged over each indicated 100-update
interval, not exact first/last single-update values or held-out dataset losses.
Total = TD + 0.1 * unweighted preference loss.

| Updates in interval | TD loss | Unweighted preference loss | Total loss |
| --- | ---: | ---: | ---: |
| 1-100 | 0.114011 | 0.171179 | 0.131129 |
| 901-1000 | 0.0256478 | 0.13204 | 0.0388518 |
| 1901-2000 | 0.0122226 | 0.112689 | 0.0234915 |
| 2901-3000 | 0.0105885 | 0.107801 | 0.0213686 |
| 3901-4000 | 0.0115793 | 0.106844 | 0.0222637 |
| 4901-5000 | 0.00939721 | 0.105342 | 0.0199314 |

All 50 intervals are retained in the execution log and summary JSON. Total interval
loss was not monotonic: minimum 0.0161566 (updates 3201-3300), maximum 0.131129
(first interval). No numerical exception or execution failure occurred. All 65 saved
agent tensors (policy, target and optimizer) were finite on post-run inspection.
This observation does not remove the documented extreme-numerical limitations.

### Initial and final playing-strength evaluation

| Phase | Seed | Color | Games | Wins | Draws | Losses | Truncated | Win rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | 54321 | white | 50 | 0 | 0 | 8 | 42 | 0% |
| initial | 54321 | black | 50 | 1 | 0 | 8 | 41 | 2% |
| initial | 98765 | white | 50 | 0 | 2 | 4 | 44 | 0% |
| initial | 98765 | black | 50 | 1 | 5 | 2 | 42 | 2% |
| final | 54321 | white | 50 | 7 | 33 | 1 | 9 | 14% |
| final | 54321 | black | 50 | 3 | 34 | 0 | 13 | 6% |
| final | 98765 | white | 50 | 4 | 31 | 0 | 15 | 8% |
| final | 98765 | black | 50 | 5 | 25 | 2 | 18 | 10% |

| Phase | Seed | Games | Wins | Draws | Losses | Truncated | Win rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | 54321 | 100 | 1 | 0 | 16 | 83 | 1% |
| initial | 98765 | 100 | 1 | 7 | 6 | 86 | 1% |
| final | 54321 | 100 | 10 | 67 | 1 | 22 | 10% |
| final | 98765 | 100 | 9 | 56 | 2 | 33 | 9% |

Combined initial: 2 wins, 7 draws, 22 losses, 169 truncations (1% outright wins).
Combined final: 19 wins, 123 draws, 3 losses, 55 truncations (9.5% outright wins).
Draws and truncations are not wins. The two separate blocks each failed the target.

The unmodified runner stores only balanced aggregate results. To provide the requested
color breakdown, a separate read-only evaluation recreated the initial seed-42 model
and loaded the final checkpoint, then called the existing single-color helper in the
same White/Black order and continuous per-seed Python RNG stream. All four blocks'
W/D/L/truncation totals matched the original runner exactly. These reproduced games
are a breakdown of the original evidence, not additional independent evaluation
blocks or an additional training attempt. The checkpoint hash was unchanged.

### Retained evidence and limitations

- [Complete execution log](checkpoints/demonstrations/attempt_1.log).
- [Checkpoint](checkpoints/demonstrations/attempt_1.pt), 18,767,084 bytes; SHA-256
  `2b884ffab7baef97ac82f29c481c586dc36f0a167872c64957d34404bb1bab9f`.
- [Timing and exit status](checkpoints/demonstrations/attempt_1_execution.json).
- [Settings, metrics and all 50 loss intervals](checkpoints/demonstrations/attempt_1_summary.json).
- [Per-color evaluation log](checkpoints/demonstrations/attempt_1_colors.log) and
  [structured per-color results](checkpoints/demonstrations/attempt_1_colors.json).
- [Relevant source hashes](checkpoints/demonstrations/attempt_1_source_hashes.json)
  and [read-only color reproduction script](checkpoints/demonstrations/attempt_1_colors.py).

These artifacts are local and ignored by Git; the selected datasets and selection
manifest remain outside the repository. No weights, datasets or source were changed
by post-run evaluation. No test suite was rerun for this experiment/documentation-only
session; the approved runner's prior verification remains 922 passing tests.

Measured wins improved over the untrained model in these blocks, but the result is
predominantly draw-heavy and does not establish consistent victories, training-seed
reproducibility, general tactical performance or an Elo rating. Held-out puzzle/game
metrics were not computed. There was no algorithm, architecture or reward change,
no tuning during execution and no extra optimization. See DIAGNOSTICS.md for the
bounded interpretation rather than attributing a unique cause to these outcomes.

## Attempt 1 behavior diagnostic - 6 December 2026 (evaluation only)

Used the unchanged attempt-1 checkpoint on CUDA with new seed **20261206**,
50 White then 50 Black games, continuous per-block Python RNG and the existing
150-agent-decision horizon. Reused `save_greedy_evaluation_game`, ChessEnv,
material_balance, checkpoint loading and the existing immediate-mate enumerator.
No optimization, target synchronization, hyperparameter tuning or dataset edits.
This is not attempt 2; two controlled training attempts remain.

### New full-game block

| Agent color | Games | Wins | Losses | Draws | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| White | 50 | 7 | 0 | 32 | 11 |
| Black | 50 | 5 | 0 | 29 | 16 |
| Total | 100 | 12 | 0 | 61 | 27 |

Outright win rate 12%. The 61% draw rate closely resembles the original 61.5%,
but these are new games, not a reconstruction of the original draw reasons.
Exact actual board endings: **57 FIVEFOLD_REPETITION, 3 STALEMATE,
1 INSUFFICIENT_MATERIAL**. Zero seventy-five-move-rule or other draws. Threefold
and fifty-move draws are not automatically claimed; truncations remain separate.
All three stalemates followed an agent move. Fivefold repetition is an automatic
outcome, not evidence that the policy intentionally chooses a draw.

Mean length: **212.65 plies (106.325 paired-move equivalents)**, or **106.17 agent
decisions**. Material uses existing pawn=1, knight/bishop=3, rook=5, queen=9 values,
from the agent's perspective, measured initially and after EVERY ply.

| Outcome | N | Mean plies | Mean final material | Final range | Mean per-game maximum advantage | Highest advantage |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Win | 12 | 48.42 | +19.58 | -8 to +44 | +21.67 | +44 |
| Draw | 61 | 206.03 | +18.13 | +2 to +34 | +26.69 | +36 |
| Truncated | 27 | 300.59 | +10.00 | +1 to +23 | +24.00 | +39 |
| Loss | 0 | N/A | N/A | N/A | N/A | N/A |

Overall mean final advantage +16.11; mean per-game maximum +25.36; absolute
maximum +44 (promotions can increase total material). Every drawn/truncated game
ended with positive material balance. Material advantage is not proof of a forced win.

There were **266 agent decision visits with a legal mate-in-one**, in **59 games**;
**12/266 (4.51%)** selected a mating move, 254 missed. These visits comprise 239
unique placement/turn/castling/en-passant positions (move counters omitted for this
uniqueness count). Repeated visits remain in the conversion denominator. Draws
contained 170 opportunities and truncations 45, all missed; wins contained 51,
of which 12 converted. Detection enumerated only immediate legal moves, without
opponent-response search or engine evaluation.

### Existing held-out tactical puzzles

Selected strictly by the checkpoint's saved whole-puzzle holdout manifest:
**295 puzzles = 151 mateIn1 + 103 mateIn2 + 41 mateIn3**, containing **480 solver
positions**. Verified every held-out identity and record count. Setup moves excluded.
Recreated the initial model using the original seed 42, construction order, spatial
architecture and device; compared it with the unchanged trained policy. Legal actions
retain stored order, with greedy argmax and the existing spatial scoring interface.
Accepted IDs come from `prepare_accepted_actions`: recorded action plus immediate mates.

First solver action only:

| Mate label | Positions | Initial recorded | Trained recorded | Initial accepted | Trained accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| mateIn1 | 151 | 7/151 (4.64%) | 41/151 (27.15%) | 7/151 (4.64%) | 43/151 (28.48%) |
| mateIn2 | 103 | 3/103 (2.91%) | 31/103 (30.10%) | 3/103 (2.91%) | 31/103 (30.10%) |
| mateIn3 | 41 | 0/41 (0.00%) | 7/41 (17.07%) | 0/41 (0.00%) | 7/41 (17.07%) |

All recorded solver positions (later positions follow the supplied line):

| Mate label | Positions | Initial recorded | Trained recorded | Initial accepted | Trained accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| mateIn1 | 151 | 7/151 (4.64%) | 41/151 (27.15%) | 7/151 (4.64%) | 43/151 (28.48%) |
| mateIn2 | 206 | 9/206 (4.37%) | 75/206 (36.41%) | 9/206 (4.37%) | 76/206 (36.89%) |
| mateIn3 | 123 | 3/123 (2.44%) | 44/123 (35.77%) | 3/123 (2.44%) | 47/123 (38.21%) |

Immediate-mate selection, restricted to solver positions with a legal mate-in-one:

| Puzzle label | Mate opportunities | Initial mating selections | Trained mating selections |
| --- | ---: | ---: | ---: |
| mateIn1 | 151 | 7/151 (4.64%) | 43/151 (28.48%) |
| mateIn2 | 103 | 6/103 (5.83%) | 45/103 (43.69%) |
| mateIn3 | 41 | 2/41 (4.88%) | 24/41 (58.54%) |

Across all 295 mate-available positions, mating selection increased from 15/295
(5.08%) to 112/295 (37.97%). First-action mateIn1 accuracy is 43/151 (28.48%)
for the trained model versus 7/151 (4.64%) initially. No first-action mate-in-one
was available in the mateIn2/3 items. Later positions were supplied from recorded
lines even when the policy's earlier choice differed: these are independent
position-selection measurements, NOT complete puzzle-solving rates. Non-accepted
moves are not established objectively wrong; alternative multi-ply solutions are
not searched. Whole-puzzle holdout does not prove position/source-game independence.

### Representative games and evidence

[Ten annotated PGNs](checkpoints/demonstrations/attempt_1_behavior_seed20261206/representative_10.pgn)
contain games 7, 54 (wins); 1, 51, 3 (fivefold draws); 15, 57 (stalemates);
73 (insufficient material); 2, 56 (truncations). Selection is illustrative: earliest
examples by outcome/color, then additional termination/color strata, then file order.
It is not a representative random subsample. There were no losses to export.
Annotations mark missed/selected immediate mates and final/maximum material.
All ten exported PGNs were reparsed and matched their original final positions.

Examples: game 51 missed 17 immediate-mate opportunities and drew by fivefold with +25 material;
game 2 missed 37.f4# and truncated at +13 while its queen repeatedly moved between
h8 and h1; game 15 missed 24.Qg6# and later stalemated with +24 material.
Game 54 converted Fool's Mate as Black; game 7 won by promotion checkmate.
These are observations of specific games, not a proof of a unique learning failure.

All artifacts are local, ignored by Git, under
[attempt_1_behavior_seed20261206](checkpoints/demonstrations/attempt_1_behavior_seed20261206/):
`diagnostic.py` (one-off script), `execution.log`, `summary.json`, `games.json`,
`tactical_positions.json`, and all 100 individual PGNs in `games/`.
The diagnostic took 23.47 s. Checkpoint SHA-256 remained
`2b884ffab7baef97ac82f29c481c586dc36f0a167872c64957d34404bb1bab9f`;
puzzle SHA-256 remained `967491a232b32eac2f012ccfddc7de43926a89e7b3523fa6717b2245f639ad4c`.
Exact in-memory comparisons also preserved policy, target, optimizer and epsilon for
both models. An optimizer-step guard was installed on the temporary instances; no
step occurred. Game-history, PGN/outcome/material and holdout alignment assertions
passed. No production code or tests changed; no test suite was rerun for this audit.

## Controlled demonstration attempt 2 - 6 December 2026

Approved comparison: fresh Spatial State-Action DQN initialized with seed 42,
with **preference_weight=1.0 instead of 0.1**. No resume. All other training and
evaluation settings matched attempt 1; only the checkpoint destination also changed.
Checkpoint metadata comparisons verified identical data summaries, whole-item
identities/splits and initial evaluation outcomes. Dataset SHA-256 values matched
the selection manifest before execution:

- Human: `67fee19688dffef74dda4cb937124623745016ac04da50901af9e1e09bf48f7a`.
- Puzzle: `967491a232b32eac2f012ccfddc7de43926a89e7b3523fa6717b2245f639ad4c`.

The 300 games and 3000 puzzles supplied 24,388 training and 2,065 holdout records
(480 puzzle records). Preparation reported no rejected, duplicate or empty items.
CUDA was verified on the RTX 4060 Laptop GPU. The separate output did not exist
before the run. Executed command (not authorization to repeat):

```powershell
python -u -m scripts.train_demonstrations --pgn data/local/human.pgn --puzzles data/local/puzzles.csv --max-games 300 --max-puzzles 3000 --max-records 30000 --holdout 0.1 --seed 42 --updates 5000 --human-fraction 0.75 --batch-size 32 --lr 0.0001 --gamma 0.99 --margin 0.1 --preference-weight 1.0 --target-every 250 --device cuda --log-every 100 --eval-seeds 54321 98765 --eval-per-color 50 --max-agent-steps 150 --checkpoint checkpoints/demonstrations/attempt_2.pt
```

### Training measurements

All 5,000 updates completed: 160,000 sampled records and 20 target synchronizations.
Preparation took 10.55 s; optimization 821.49 s (13 min 41.49 s), at 6.086 updates/s
and 194.77 sampled records/s. Entire process took 909.88 s (15 min 9.88 s), from
10:34:50.72 to 10:50:00.60 local time (+01:00), exiting successfully. Attempt 1
optimization took 572.83 s, at 8.729 updates/s and 279.31 records/s.

There was an unexplained 164.83 s interval covering updates 1801-1900. It is included
in the reported duration; no time was removed. Thus this is not a clean compute-cost
comparison of the loss weights. No numerical exception occurred; saved agent tensors
were finite. No production code, tests, learning settings other than the approved
weight, or data were changed.

Losses below are means over the preceding 100 updates, not measurements before training:

| Update | TD | Unweighted preference | Total (weight 1.0) |
| --- | ---: | ---: | ---: |
| 100 | 0.117332 | 0.142718 | 0.260050 |
| 1000 | 0.0350784 | 0.107562 | 0.142640 |
| 2000 | 0.0140402 | 0.104145 | 0.118185 |
| 3000 | 0.0114765 | 0.102321 | 0.113797 |
| 4000 | 0.0119094 | 0.101499 | 0.113408 |
| 5000 | 0.00989787 | 0.100619 | 0.110517 |

Attempt 1 first/last interval TD: 0.114011 / 0.00939721; unweighted preference:
0.171179 / 0.105342; total: 0.131129 / 0.0199314. Total losses use different
weights and are not directly comparable objectives. All 50 intervals are retained.

### Original balanced evaluation blocks

Each block has 100 games, 50 per color, with the same 150-agent-decision horizon.
Initial outcomes were identical for both attempts. Counts below are wins/draws/losses/
truncations; truncations are not draws.

| Seed | Initial W/D/L/T | Attempt 1 final W/D/L/T | Attempt 2 final W/D/L/T | Final win rate: 1 -> 2 |
| --- | --- | --- | --- | --- |
| 54321 | 1/0/16/83 | 10/67/1/22 | 15/73/1/11 | 10% -> 15% |
| 98765 | 1/7/6/86 | 9/56/2/33 | 10/80/0/10 | 9% -> 10% |

Combined final outcomes: attempt 1, 19/123/3/55; attempt 2, 25/153/1/21.
The requirement of at least 70 outright wins in EACH block was not achieved.

### Repeated evaluation-only behavior diagnostic

The existing temporary diagnostic was reused with only the attempt label, checkpoint
path and expected hash changed. Seed 20261206, 50 games per color, no draw claims,
identical horizon and held-out puzzle identities. No optimization occurred. Diagnostic
time was 28.50 s. Policy, target, Adam state and epsilon were compared before/after;
an optimizer-step guard and PGN/outcome/material/alignment assertions passed.

| Measurement | Attempt 1 | Attempt 2 |
| --- | ---: | ---: |
| Wins / draws / losses / truncations | 12 / 61 / 0 / 27 | 8 / 80 / 2 / 10 |
| Outright wins | 12% | 8% |
| Fivefold repetition draws | 57 | 70 |
| Stalemates | 3 | 10 |
| Insufficient-material draws | 1 | 0 |
| Move-count / other draws | 0 / 0 | 0 / 0 |
| Mean plies | 212.65 | 164.85 |
| Mean agent decisions | 106.17 | 82.32 |
| Mean final material advantage | +16.11 | +22.10 |
| Mean per-game maximum advantage | +25.36 | +28.71 |
| Highest material advantage | +44 | +46 |
| Mating selections / immediate-mate visits | 12/266 (4.51%) | 8/345 (2.32%) |
| Games with an available immediate mate | 59 | 58 |

Attempt 2 White: 6 wins, 38 draws, 0 losses, 6 truncations; Black: 2 wins,
42 draws, 2 losses, 4 truncations. All ten stalemates followed the agent's move.
The 345 mate opportunities include repeated visits, comprising 286 distinct positions
by placement/turn/castling/en-passant. 337 opportunities were missed. Draws contained
274 opportunities, truncations 30, and wins 41 (8 converted); losses contained none.
Detection used legal-move enumeration and immediate terminal checks only.

Material uses existing 1/3/3/5/9 values, measured from the agent's perspective after
every ply. Promotions can increase the total available material.

| Attempt 2 outcome | N | Mean plies | Mean final advantage | Final range | Mean per-game maximum | Highest advantage |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Win | 8 | 43.00 | +32.38 | +24 to +43 | +32.38 | +43 |
| Draw | 80 | 162.71 | +22.93 | +5 to +45 | +29.05 | +46 |
| Loss | 2 | 60.00 | +5.00 | -1 to +11 | +13.00 | +26 |
| Truncated | 10 | 300.40 | +10.70 | 0 to +20 | +26.20 | +31 |

Attempt 1 mean final material by outcome was +19.58 wins, +18.13 draws and +10.00
truncations, with no losses. Material is not proof of a forced win. Different policy
trajectories mean the two game-position distributions are not matched samples.

### Held-out tactical position comparison

All 295 whole-puzzle identities and 480 solver records matched attempt 1 exactly;
all reconstructed initial-model selections matched its previous audit. Initial
accuracies remain those in the attempt 1 tables above. Setup moves are excluded.
Accepted actions are the recorded move plus every legal immediate mate.

| First solver position | N | Attempt 1 recorded / accepted | Attempt 2 recorded / accepted |
| --- | ---: | --- | --- |
| mateIn1 | 151 | 41 (27.15%) / 43 (28.48%) | 52 (34.44%) / 54 (35.76%) |
| mateIn2 | 103 | 31 (30.10%) / 31 (30.10%) | 38 (36.89%) / 38 (36.89%) |
| mateIn3 | 41 | 7 (17.07%) / 7 (17.07%) | 14 (34.15%) / 14 (34.15%) |

| All supplied solver positions | N | Attempt 1 recorded / accepted | Attempt 2 recorded / accepted |
| --- | ---: | --- | --- |
| mateIn1 | 151 | 41 (27.15%) / 43 (28.48%) | 52 (34.44%) / 54 (35.76%) |
| mateIn2 | 206 | 75 (36.41%) / 76 (36.89%) | 82 (39.81%) / 84 (40.78%) |
| mateIn3 | 123 | 44 (35.77%) / 47 (38.21%) | 54 (43.90%) / 58 (47.15%) |

Immediate-mate selection restricted to mate-available positions: mateIn1 43/151 ->
54/151; mateIn2 45/103 -> 46/103; mateIn3 24/41 -> 27/41. Combined: 112/295
(37.97%) -> 127/295 (43.05%), versus initial 15/295 (5.08%). These are independent
position-selection results on the supplied solution lines, NOT complete puzzle-solving
rates. No alternative multi-ply solutions were searched. Non-accepted actions are not
proven incorrect, and whole-item separation does not prove position independence.

### Retained evidence and budget

- [Checkpoint](checkpoints/demonstrations/attempt_2.pt), SHA-256
  `0884c8f2da7e843ed5a67a15066c78e19093f8cc2e0501b34055c7d4448ac91b`.
- [Complete execution log](checkpoints/demonstrations/attempt_2.log),
  [execution timestamps](checkpoints/demonstrations/attempt_2_execution.json),
  [settings, outcomes and loss intervals](checkpoints/demonstrations/attempt_2_summary.json).
- [Behavior and tactical summary](checkpoints/demonstrations/attempt_2_behavior_seed20261206/summary.json),
  [diagnostic log](checkpoints/demonstrations/attempt_2_behavior_seed20261206/execution.log),
  [per-game evidence](checkpoints/demonstrations/attempt_2_behavior_seed20261206/games.json),
  [tactical selections](checkpoints/demonstrations/attempt_2_behavior_seed20261206/tactical_positions.json).
- [Ten annotated representative PGNs](checkpoints/demonstrations/attempt_2_behavior_seed20261206/representative_10.pgn):
  games 9, 60, 1, 51, 8, 81, 76, 12, 55, 2. Illustrative selection by outcome/color,
  then termination/color, then file order. All ten reparsed and matched final positions.
  All 100 individual PGNs and the one-off diagnostic script are retained alongside.

Attempt 1's checkpoint hash remained unchanged. Artifacts are local and ignored by
Git; no production code or tests changed and no test suite was rerun for this
experiment/documentation task. Two of the three allowed training attempts have now
been used. The final attempt remains unspent; there was no automatic further run.

## Online attempt 3 completed - 6 December 2026

The approved command completed with exit code 0 in 3,706.00 s. Parent attempt-1
policy/target transferred unchanged initially; fresh Adam and fresh online PER.
2,000 alternating-color episodes, maximum 150 learner decisions, seed 67890,
CUDA, epsilon .30 -> .05 with .998 decay only on updating episodes, replay 10,000,
warm-up 1,000, batch 32, lr .0001, gamma .99, one ordinary DQN update/decision,
target sync 10 episodes, checkpoint every 100, progress every 25. Truncation
bootstrapping enabled; existing -.1 truncation penalty and all other rewards intact.
No tuning, automatic checkpoint selection or early stopping occurred.

Exploratory training: 261 wins, 727 draws, 17 losses, 995 truncations; mean 120.812
decisions, 240,625 optimization updates, final epsilon .05, replay size 10,000.
These are not greedy playing-strength measurements.

| Checkpoint | Seed 54321 W/D/L/T | Seed 98765 W/D/L/T |
| --- | --- | --- |
| Loaded baseline | 10/67/1/22 | 9/56/2/33 |
| Episode 1,000 | 11/39/3/47 | 6/40/1/53 |
| Episode 2,000 | 11/45/1/43 | 13/43/1/43 |

All twenty periodic checkpoints and the complete execution/progress logs remain
under `checkpoints/online/`. Primary evaluations isolate training state. No run
was restarted. The intended seed-20261206 behavior/held-out tactical follow-up was
not executed before the later evaluation requests; no attempt-3 tactical result
is claimed. Attempts 1/2 retain their historical diagnostics unchanged.

## Experiments 04 and 04B - December 2026

04 reproduced all historical neural baselines (19/25/24 wins per 200 for attempts
1/2/3). Immediate-mate hybrids produced 108/114/133 wins; +44.5/+44.5/+54.5 pp.
Attempt-3 hybrid blocks were 64 and 69, below the original two-block criterion.
The shared block RNG was not an exact game-by-game pairing after early mates.
No training or model selection occurred. Evaluation elapsed: 152.08 s.

04B: master seed 2026122304, 1,000 independent per-game seeds, ten 100-pair blocks,
50 White/50 Black per block, 150 learner decisions. Neural/hybrid executions reset
all RNGs and preserve action order. All 1,000 paired prefixes passed verification;
all original wins persisted. Hybrid wins exactly equaled neural games with an
available mate (757); 636 previously non-winning outcomes became victories.

| Policy | W/D/L/T | White wins / 500 | Black wins / 500 | Mean decisions |
| --- | --- | ---: | ---: | ---: |
| Pure neural | 121/405/13/461 | 69 | 52 | 120.478 |
| Hybrid | 757/83/11/149 | 401 | 356 | 74.770 |

Hybrid block wins: 78,81,76,73,71,78,77,70,77,76; all ten >=70. Rate 75.7%,
Wilson 95% 72.95-78.26%, block minimum/maximum 70/81%. First mate decision mean
57.49, median 51, range 5-147. Evaluation elapsed: 803.20 s. The later full PGN
audit recorded 29,457.12 s wall time with an unexplained prolonged interval; it
must not be treated as pure compute throughput. All 2,000 PGNs and checkpoint
integrity were verified. This achieves the expanded hybrid milestone, not pure
neural strength or the original 04 two-block outcome retroactively.

The 243 hybrid non-wins comprised 53 repetitions, 21 stalemates, 7 insufficient
material, 2 seventy-five-move draws, 149 horizons and 11 defeats. Mean/median final
advantage +11.31/+11; thresholds >=5/9/15: 187/144/79 games (overlapping classes).
Opponent bare king: 130; with own rook/queen: 88. Immediate own-move reversals on
>=30% of ALL learner decisions: 78 games. These are descriptive classifications,
not proven winning positions.

## Experiment 04C - control policies

Exactly the 04B seed/color/block manifest; 6,000 new games, G reused without replaying
04B. A/B random control pairs share exact prefixes and all 1,000 checks passed.
CPU rule policies use a private `random.Random("04C:learner:{seed}")`; the opponent
retains the 04B global seed and one discarded draw per learner decision. This
preserves opponent RNG consumption as far as policy-dependent legal moves allow.
Neural controls use CUDA and the unchanged 04B per-game initialization.

| Policy | W/D/L/T | Win rate | Wilson 95% | Blocks >=70 | Mate games | Mean material | Mean decisions | Seconds |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A: RandomAgent | 64/144/70/722 | 6.4% | 5.04-8.09% | 0 | 524 | -0.25 | 137.43 | 49.80 |
| B: RandomAgent + mate | 524/64/47/365 | 52.4% | 49.30-55.48% | 0 | 524 | +2.76 | 96.58 | 39.69 |
| C: highest-value capture + mate | 853/79/1/67 | 85.3% | 82.97-87.36% | 10 | 853 | +26.84 | 56.04 | 23.02 |
| D: seed-42 fresh spatial reference + mate | 204/16/120/660 | 20.4% | 18.02-23.01% | 0 | 204 | -4.67 | 120.39 | 197.79 |
| E: attempt 1 + mate | 560/321/5/114 | 56.0% | 52.91-59.05% | 0 | 560 | +17.71 | 67.86 | 115.64 |
| F: attempt 2 + mate | 671/271/4/54 | 67.1% | 64.13-69.94% | 3 | 671 | +21.75 | 52.84 | 94.34 |
| G: attempt 3 + mate (reused 04B) | 757/83/11/149 | 75.7% | 72.95-78.26% | 10 | 757 | +19.80 | 74.77 | reused |

Elapsed: 523.65 s for 6,000 new games; G evaluation time
is not counted again. Per-policy throughput and all block/color metrics are retained
in the [compact JSON](experiments/2026-12-randomagent/results.json).
The 45-minute planning budget was not exceeded.

D follows documented seed 42 and original constructor settings, but no historical
initial-weight checkpoint exists for exact certification: it is a freshly initialized
reference, one initialization only. Paired per-seed outcome differences are saved;
only A/B isolate a single intervention with exact common prefixes. Across different
policies, comparison is empirical, not an isolated causal account of learning.

Checkpoints were unchanged before/after every evaluation. No real-data optimization,
reward/model changes or subsequent experiments occurred. Release verification:
50 evaluator tests, 181 related tests and 980 full-suite tests passed. Tests used
an isolated working directory to preserve legacy PGNs. Full large/local artifacts
are retained under `checkpoints/evaluations/`; compact public provenance/results,
hashes, RNG conventions and commands are in `experiments/2026-12-randomagent/`.
