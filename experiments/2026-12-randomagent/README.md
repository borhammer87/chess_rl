# December 2026 RandomAgent research phase

Compact, portable release evidence is in [results.json](results.json). No weights,
datasets, replay, full PGN collections or private machine paths are published here.
Full local evidence remains under the ignored `checkpoints/` directories referenced
in the JSON. Checkpoint hashes identify the required external/local weights; they
are not downloadable from this release. Historical raw data paths in documentation
are normalized to `data/local/` for portability.

## 04C controls

| Policy | W/D/L/T | Win rate | Wilson 95% | Blocks >=70 | Mate games | Mean material | Mean decisions | Seconds |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A: RandomAgent | 64/144/70/722 | 6.4% | 5.04-8.09% | 0 | 524 | -0.25 | 137.43 | 49.80 |
| B: RandomAgent + mate | 524/64/47/365 | 52.4% | 49.30-55.48% | 0 | 524 | +2.76 | 96.58 | 39.69 |
| C: highest-value capture + mate | 853/79/1/67 | 85.3% | 82.97-87.36% | 10 | 853 | +26.84 | 56.04 | 23.02 |
| D: seed-42 fresh spatial reference + mate | 204/16/120/660 | 20.4% | 18.02-23.01% | 0 | 204 | -4.67 | 120.39 | 197.79 |
| E: attempt 1 + mate | 560/321/5/114 | 56.0% | 52.91-59.05% | 0 | 560 | +17.71 | 67.86 | 115.64 |
| F: attempt 2 + mate | 671/271/4/54 | 67.1% | 64.13-69.94% | 3 | 671 | +21.75 | 52.84 | 94.34 |
| G: attempt 3 + mate (reused 04B) | 757/83/11/149 | 75.7% | 72.95-78.26% | 10 | 757 | +19.80 | 74.77 | reused |

Six thousand new executions; G reuses the 1,000 verified 04B hybrid games.
04C elapsed: 523.65 seconds. A/B exact prefix checks:
1,000/1,000. The other comparisons use common seeds but different policies and
trajectories, not an isolated single-intervention causal design.

## Reproduction

Use the repository's existing chess-rl environment (PyTorch 2.11.0+cu130,
python-chess 1.11.2, NumPy, pytest; RTX 4060 Laptop GPU for these neural runs).
From the repository root, with the three hashed checkpoints and completed 04B
artifacts available, use a NEW output directory:

```powershell
python -u -m scripts.evaluate_mate_override --controls checkpoints/evaluations/mate_override_04b_20261223_110602 --device cuda --output checkpoints/evaluations/NEW_04C
```

This command runs evaluation, not training. It is documentation, not a request to
repeat the completed experiment. `--paired` creates the fixed 04B protocol; without
either flag, the original 04 historical block protocol remains unchanged.

The seed manifest is reconstructed by `paired_manifest()` with master seed
2026122304. Its original JSON SHA-256 is recorded. CPU/CUDA equivalence is not
promised. D is one seed-42 freshly initialized reference following the original
construction recipe, not certified against a saved historical initial checkpoint.
The 04B historical audit elapsed time includes an unexplained long interval;
do not use that audit duration as a compute-throughput benchmark.
Legacy per-game `neural` action/condition fields mean the base proposal for rule
controls too; explicit A-G labels and PGN Policy headers identify the actual policy,
not a claim that RandomAgent or the capture control is neural.
