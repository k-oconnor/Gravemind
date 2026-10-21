# Gravemind research context

Gravemind is Kevin's model family for studying small, explicitly addressed neural blocks, learned routing and compositional computation through a shared workspace. The name and repository separation were requested on October 21, 2026.

## Purpose

The organizing research objective is an intelligent system that accumulates compact, executable knowledge through experience, validates it through experiments, and composes it into increasingly capable reasoning and action. Kevin describes the broader ambition as building a major causal neuro-symbolic world model. Gravemind contributes an experimental neural substrate to that larger effort.

Work should advance dissertation publication, discover interesting experiments, and synthesize earlier research. Novelty claims require their own evidence. Explicit lexical addresses ground the input token identities; learned workspace coordinates and block functions still require interpretation.

## Model under training

| Component | Configuration |
| --- | --- |
| Parameters | 96,621,008 |
| Atomic blocks | 1,536 |
| Explicit lexical addresses per block | 64 tokens, observed at the current and previous two positions |
| Block hidden width | 128 |
| Read and write ports | 64 each |
| Workspace width | 512 |
| Routing | Four selected blocks per token per pass |
| Recurrent computation | Two passes with shared weights |
| Communication | Eight-head causal attention, Q/K RoPE, base 10,000 |
| Initial workspace | Learned position-independent vector |
| Vocabulary | Train-fitted 50,000-token byte-level BPE |
| Training context | 512 tokens |
| Optimizer | Muon on hidden matrices; AdamW on router, embeddings, readout, gains and biases |
| Precision | BF16 activations; FP32 parameters, router, residual workspace and optimizer state |
| Effective update batch | Four sequences per microbatch, four accumulated microbatches; 8,192 targets |

Block up/down weights are stored as banks. Muon treats each block as an independent matrix, with the correct input/output orientation. The bank axis is not flattened into one optimization matrix. Sparse execution does not remove dense optimizer state or guarantee independent updates under momentum and global clipping.

The shared workspace contains no new dense token embedding. Token embeddings serve the router; explicit token indicators feed the blocks. RoPE replaced the learned absolute-position table in the larger model.

## Data

The 50k corpus preserves the original expanded corpus's source text, document order and train/validation/test assignments. It contains 1,409,152,971 training tokens:

| Domain | Training tokens | Training sequence share |
| --- | ---: | ---: |
| FineWeb Edu | 712,765,384 | 60% |
| FineWeb | 690,085,523 | 30% |
| Gutenberg | 6,302,064 | 10% |

About 1,168,960,149 tokens belong to documents long enough for 512-token windows. Sampling is with replacement over eligible within-document windows. Books therefore repeat much more often than their fraction of the available corpus would suggest. Book validation uses held-out endings of the same 33 books; two whole books remain in the untouched test split.

Tokenizer SHA-256: `82511a3fa3aef31a09933c985aca9a1e0e0a982cb64a03debde57c6da479db8f`. The earlier 5k tokenizer had SHA-256 `36371fcb0b909f690fb7946507c1d9f3630f5394afab245accc97bdaf5b1732d`. The tokenizer and its fitting record are retained under `artifacts/`; the large token arrays remain external.

Raw NLL across these vocabularies is not comparable. The larger runner reports bits per byte, excluding reserved-token bytes, alongside token NLL. Its fixed validation windows differ from those of the earlier context-128 runs.

## Operational decisions

The user explicitly accepts exploratory training without a standard transformer baseline. Earlier evaluations are single-seed experiments, and equal target budgets do not imply equal compute.

Checkpoints overwrite a single resumable file every half-hour, with a final save on completion or clean stop. Initial and per-improvement weight snapshots are disabled. Historical cleanup deleted 74 old checkpoint files and retained the best older four-pass reference; the cleanup receipt is preserved in `provenance/research/`.

The active run began October 21 at approximately 10:16 AM PDT under source manifest `f51f8ee7d670a008378aa533dae18bf471bea8a7721184ce16638cf6dd58e9ac`. Its eight-hour wall budget includes validation, sampling and saves after setup. It remains in the legacy repository until completion. Use `python experiments/status.py` for live state; exported metrics are dated snapshots.

This repository establishes the canonical code and context for future work. Its source paths and imports constitute a new source identity, so future training needs a Gravemind manifest approval.

## Current research questions

1. Does greater bank capacity produce more reusable and interpretable computation?
2. Can mixed-depth training produce a checkpoint that benefits from adjustable inference passes?
3. Can block updates acquired on separate data be merged while preserving their shared workspace interface?
4. How should the workspace, router and block library be versioned as knowledge accumulates?

The federated queue is a proposed direction. Its design is pinned in [Federated block updates](FEDERATED_DESIGN.md). The weighted-logic replacement experiments are deferred; their failures and repairs remain in [Research history](RESEARCH_HISTORY.md).

## Scaling direction

Kevin is interested in approaching a billion parameters on the local 24 GiB RTX 3090, especially by adding blocks while preserving sparse top-4 execution. That remains a planning target. The measured training peak for the current 96.6M model is about 4.10 GiB of PyTorch allocations including accumulation; total board usage also includes other workflows. Larger optimizer states, routing tables and temporary gradients need measurement at intermediate sizes. Corpus size and per-block exposure must grow with stored capacity.
