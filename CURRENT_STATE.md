# Current state

## Release 0.10.0 - December 2026 consolidation

The hybrid RandomAgent milestone is achieved under the expanded 04B protocol.
The pure neural objective remains unmet. All three original training attempts
completed; the former fixed cap is replaced by hypothesis-driven, explicitly
approved compute budgets, not automatic permission for more training.

- Demonstration attempts 1/2: 5,000 updates each; historical primary wins 10/9
  and 15/10 out of 100 per seed.
- Online attempt 3: 2,000 episodes, 240,625 updates; final primary wins 11/13.
  Parent policy/target preserved initially; fresh Adam/replay. No architecture,
  learning-rule or reward changes. The seed-20261206 attempt-3 behavior/tactical
  follow-up was not executed; do not claim those measurements exist.
- 04: immediate-mate override improved all three policies, but none reached
  70 wins in both original blocks (attempt 3 hybrid: 64/69).
- 04B: 121/1,000 neural versus 757/1,000 hybrid wins; Wilson 95% 72.95-78.26%;
  all ten hybrid blocks >=70. All 1,000 pairs verified; 636 outcomes converted.
- 04C: A/B/C/D/E/F/G wins: 64/524/853/204/560/671/757 out of 1,000 each.
  Six thousand new games; G reused 04B. Exact A/B pairing passed. See the
  [compact evidence](experiments/2026-12-randomagent/README.md) for all controls,
  RNG differences, initialization caveat and reproducible settings.

The learned hybrid beats the random+mate control but does not beat the simple
highest-value-capture+mate control. Learned fallback behavior contributes measurable
value over the fresh reference; this is not a general chess-strength or Elo claim.

## Implementation and verification

Existing spatial State-Action DQN, encoders, learning/replay/checkpoint formats and
rewards are unchanged. Standalone scripts provide bounded demonstration training,
online continuation and historical/paired/control evaluation. Control rules live
only in the evaluator, not production agents. Pure neural inference remains exposed.
Verification: 50 evaluator tests, 181 related tests, 980 full-suite tests passed.
Original experimental artifacts/checkpoints are retained locally and excluded from
Git. Compact JSON evidence is published; full collections and weights are not.

## Next approved direction, not implemented

Prepare a small proposal for immediate-mate recognition from the agent's own games,
using exact chess-rule labels. First define separated train/evaluation data with
position/transposition leakage controls, provenance and fixed reserved evaluation.
Then test supervised selection with the existing spatial representation. Consider
afterstates only if initial evidence justifies them. Measure unseen-position
generalization and retention of existing skills before integrating anything.
No dataset generation, new training, architecture change or next experiment has
started. Obtain explicit scope and budget approval for that phase.

History: [TRAINING_STATUS.md](TRAINING_STATUS.md), [DECISIONS.md](DECISIONS.md),
[diagnostic evidence](DIAGNOSTICS.md), and the [previous status snapshot](docs/history/pre_04c_status.md).
