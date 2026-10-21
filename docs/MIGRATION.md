# Gravemind repository separation

Kevin designated Gravemind as a separate project on October 21, 2026. This repository owns new model development, experiment specifications, research context and the proposed federated block-update direction.

## Code ownership

The public model is `gravemind.Gravemind`. Its package contains the atomic block bank, RoPE workspace model, Muon/Adam optimizer adapter, data reader, artifact resolver, atomic checkpoint helpers and optional telemetry. Training and data preparation are under `experiments/`; the model, data, optimizer and source-gate checks are under `tests/`.

The implementation is extracted from the atomic language-model branch, with local imports and artifact paths adapted to the new repository. It does not import the RBL repository at runtime. The original bank initialization and parameter names are retained for checkpoint compatibility. Internal legacy bank helper code remains as a compatibility foundation; the public model family and future experiments are Gravemind.

The extraction ledger records original and destination hashes and source transformations in `provenance/extraction.json`. Selected original sources, source manifests, approvals, research records and experiment evidence are preserved under `provenance/`. The original 736-file source manifest describes the original repository, not a runnable manifest for this smaller extraction.

## The active run

The already-approved eight-hour model continues in its original location, under the original manifest digest. Its process, checkpoint path, corpus and source files are unchanged. `artifacts/runs.json` identifies it; `artifacts/local_paths.json` maps this machine's external paths. `python experiments/status.py` reads its live state.

Exported evidence is a point-in-time snapshot, including only complete JSONL records. Checkpoint binaries and token arrays are referenced rather than duplicated. The running job can advance after the snapshot was taken. Its final results can be imported after completion as a new evidence record.

## Portable artifacts

`GRAVEMIND_DATA_ROOT` or `artifacts/local_paths.json` locates external token arrays. Paths are machine-local; dataset manifests and tokenizer hashes establish content identity. The 50k tokenizer and fitting record are tracked because they are small and define lexical identity. Large data, checkpoints and runtime outputs are ignored by Git.

Future checkpoint relocation should occur after the original run finishes, with verified hashes and an updated artifact binding. Moving checkpoints is not required to use the standalone code.

## New source identity

The Gravemind source layout and import paths differ from the approved original source. Legacy approvals are kept as history, while the new active approval registry starts empty. A fresh Gravemind candidate is supplied for review; no new training is started by extraction or repository creation.

CPU parity validation compares the original and extracted model's fresh state and logits at one, two and four passes. Repository unit tests verify optimizer and data behavior and the source-approval gate. Validation records are under `provenance/validation/`.

The repository is initially local. No remote repository or public distribution license has been selected. Third-party Muon code retains its MIT license.
