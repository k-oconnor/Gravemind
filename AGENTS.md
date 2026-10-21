# Gravemind working context

Read `docs/CONTEXT.md` and the relevant research-history section before continuing this project. Gravemind is the user-confirmed name for this model family. This repository is its canonical home for new development.

## Research priorities

Connect work to Kevin's goals: publish the dissertation, find useful experiments, and synthesize past work toward a causal neuro-symbolic world model. Gravemind currently provides a neural language-model testbed. Preserve the distinction between token grounding, local functional contributions, reusable concepts and causal world-model capability.

The user accepts baseline-less exploratory runs. Do not introduce a standard-LM baseline as a prerequisite. Keep negative results. The weighted-logic branch is deferred by user decision. Federated learning and queued block updates are proposals, not implemented capabilities or automatic follow-on tasks.

## Active legacy run

The approved October 21 eight-hour run remains in the original repository. Locate it through `artifacts/runs.json` and ignored `artifacts/local_paths.json`; inspect `python experiments/status.py` before reporting status. Do not infer completion from elapsed time.

Do not modify the legacy run's inventoried Python sources, move its output or alter its approved manifest while it is active. Source separation here is non-destructive. New code imports only Gravemind modules; the old repository is an external artifact location and provenance reference.

## Source approval

Every new training or scientific benchmark run must use `experiments/source_consistency.py` with an exact source-manifest digest approved by the user and registered in `experiments/source_pins/approved.json`. Unit tests and read-only audits of frozen artifacts are exempt.

Prepare and test a concrete constructor, runner, configuration and complete Python inventory before requesting new source approval. Never self-approve, refresh a historical hash to make a gate failure pass, weaken the gate or transfer a legacy approval to changed code. Archived legacy manifests under `provenance/legacy_source_pins` are historical records, not active Gravemind approvals.

The checked runner must instantiate the supplied constructor and save the source-manifest digest in checkpoints. Preserve source receipts and the approved manifest. A source pin establishes identity, not scientific correctness.

## Checkpoint and artifact policy

Overwrite one rolling resumable checkpoint per arm every 1,800 seconds, and save on final completion or clean stop. Do not accumulate initial, per-improvement or versioned weight snapshots. Log best scores without saving a separate best model unless the user changes this policy.

Keep datasets, checkpoint binaries, runtime outputs and machine-specific paths out of Git. Preserve the recorded tokenizer, dataset and checkpoint hashes. Artifact path changes must resolve to the same approved contents. Resume requires compatible architecture, address layout, tokenizer, optimizer and data state.

## Evidence and verification

Record hypotheses, implementations, measured results and user decisions separately. Use the current run's actual status, not stale snapshots. Raw NLL across the 5k and 50k tokenizers is not comparable. Byte-normalized metrics also need their evaluation scope stated.

Each token selects four blocks per pass; a worker processing many tokens can touch most blocks. Stable block IDs do not imply stable semantics across different tokenizers or workspace versions. Momentum, dense optimizer state and global gradient clipping are distinct from strict local learning.

Before committing changes, run the relevant unit checks. Preserve checkpoint state-dict compatibility unless a declared architecture change requires otherwise. Current portable source has a different source identity from the active legacy run even when numerical outputs match.
