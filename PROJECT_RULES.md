# Project rules

## Purpose and evidence

This is an educational reinforcement-learning project. Prioritize measured playing
strength and understanding over infrastructure, test counts or increasingly large
experiments. The current repository and retained artifacts are the source of truth.
Distinguish measurements, interpretations and hypotheses. Never claim unperformed
tests or uninspected evidence. Keep code, comments and documentation in English.

## Inspection and scope

For ordinary development, inspect CURRENT_STATE.md, these rules, relevant code and
tests, and Git status. Consult ROADMAP.md and historical documents when relevant.
Reserve exhaustive repository-wide inspection for audits and major architecture
changes. Reuse completed reads and checks unless changes or uncertainty justify
repeating them. Keep progress reports concise and save detailed logs to disk.

Codex implements and verifies authorized work; ChatGPT may provide technical and
experimental review; the user approves scope and experiments. Do not silently
advance to a subsequent research phase or expand a compute budget.

## Experiments

- Prefer small experiments with explicit hypotheses, controls, seeds, metrics,
  success criteria and compute budgets fixed before execution.
- The former three-training-attempt cap is retired. Use hypothesis-driven budgets
  and explicit approval for each training experiment; this is not unlimited approval.
- Hybrid chess knowledge is permitted in clearly labeled, approved experiments.
  Measure pure neural performance separately; do not attribute programmed rules to
  neural learning. No additional search or heuristics without scoped approval.
- Preserve checkpoints, datasets, seeds and prior results. Use non-overwriting
  output directories. Do not tune, select checkpoints or extend runs based on
  intermediate results unless that procedure was approved in advance.
- Report failures and retain completed evidence before recovery. Track throughput;
  investigate budget overruns without restarting completed work automatically.
- Material advantage and puzzle selection are not proven winning positions, Elo,
  or general playing strength. RandomAgent is a limited benchmark.

## Implementation and verification

Prefer the smallest practical change and existing infrastructure. Explain the
motivation and educational consequences. Avoid unrelated refactors, frameworks or
robustness work. Add focused behavioral tests and run relevant regression tests.
Run the complete suite once before release consolidation; repeat only when later
behavioral changes or failures justify it. Protect generated artifacts from tests
using isolated working directories. For documentation-only changes, check links,
consistency and whitespace; do not rerun training or the full suite unnecessarily.

## Documentation and releases

CURRENT_STATE.md is the concise present snapshot; ROADMAP.md is the next sequence;
README.md describes use; ARCHITECTURE.md describes implementation; DECISIONS.md
preserves durable choices; TRAINING_STATUS.md preserves measured runs; DIAGNOSTICS.md
separates evidence from hypotheses. Historical records do not authorize new work.
Update affected documents, preserving important history without duplicating it.

Preserve unrelated staged/unstaged changes. Commit, tag and push only when authorized.
Review staged changes, tests and whitespace. Never publish credentials, private
machine paths, datasets, model weights, replay, caches or complete generated game
collections. Retain compact reproducibility evidence. Follow existing versioning,
use normal pushes, and do not rewrite history or overwrite tags. Report precise
remote/authentication blockers and preserve local commits if publishing fails.
