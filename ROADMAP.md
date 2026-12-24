# Roadmap

## Completed

- [x] Chess environment, legal encoders, DQN and spatial State-Action variant.
- [x] Online PER, target synchronization, checkpointing and isolated evaluation.
- [x] Human/puzzle ingestion and combined demonstration TD/preference updates.
- [x] Two controlled demonstration runs and online continuation attempt 3.
- [x] 04: immediate-mate intervention, historical baselines reproduced.
- [x] 04B: independently seeded paired evaluation; hybrid RandomAgent milestone.
- [x] 04C: random, material-capture and untrained/trained neural controls.
- [x] Release 0.10.0: consolidate verified scripts, tests and compact evidence.

## Next educational phase (proposal only)

- [ ] Define a small own-game position dataset with exact immediate-mate labels.
- [ ] Reserve unseen games/position families; prevent duplicate/transposition
  leakage before generating or training on the final split.
- [ ] Establish pure neural baseline selection, non-mate controls and retention
  measurements using the existing Spatial State-Action DQN representation.
- [ ] Propose a small supervised mate-selection experiment with an explicit compute
  budget and immutable success criteria; obtain training approval.
- [ ] Evaluate generalization and integration without destroying existing abilities.
- [ ] Consider afterstate representation only if the first results justify it.

Pure neural reliable RandomAgent victories remain unmet. Hybrid performance is
reported separately. No Elo rating is established. Mixed replay, deeper search,
additional heuristics and generalized infrastructure are not prerequisites.

The former three-attempt rule is retired; each new experiment requires a hypothesis,
controls, authorization and compute budget. Historical roadmap phases and abandoned
next-step instructions are retained in [the archive](docs/history/pre_04c_status.md),
not an active backlog. Read [CURRENT_STATE.md](CURRENT_STATE.md) first.
