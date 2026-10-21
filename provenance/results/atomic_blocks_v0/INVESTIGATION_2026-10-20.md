# Atomic block pilot: timing and frozen-checkpoint investigation

This supplements the completed pilot without modifying training source, its pin, checkpoints, or original results. Evidence: `results.json`, per-arm `history.json`, `environment.json`, `source_receipt.json`, `frozen_diagnostics_2026-10-20.json` and `routing_path_audit_2026-10-20.json`. The two audit scripts alongside this note preserve the post-run protocol and script hashes. No new training occurred.

## Resource records

Hardware: NVIDIA RTX 3090; PyTorch 2.5.1+cu121; FP32. Each arm saw 1,048,576 training targets and used approximately 2.486 million parameters. Timing is measured wall time, not an estimate from parameter count.

| Arm | Training + validation seconds | Targets/second | Peak PyTorch allocation MiB | Total arm seconds |
|---|---:|---:|---:|---:|
| Learned routing, 3 passes | 33.85 | 30,980 | 373.69 | 35.57 |
| Learned routing, 1 pass | 12.02 | 87,239 | 231.71 | 13.00 |
| Fixed routing, 3 passes | 30.53 | 34,345 | 369.87 | 32.18 |
| Dense, 3 passes | 13.24 | 79,223 | 204.95 | 13.94 |

Total arm times include final evaluations and samples. The training-through-validation timer includes validation and some preceding checkpoint/logging overhead; it is not isolated kernel time. Peak allocation is live memory managed by PyTorch, not all reserved CUDA memory or board usage. Initialization, corpus preparation, and these post-run audits are outside the arm timing. FLOPs, energy, continuous GPU utilization, and kernel-level training profiles were not logged.

The sparse prototype is approximately 2.6 times slower than the dense control by this training/validation timer and uses more peak allocation. It materializes selected expert weight tensors separately for dispatched calls rather than batching all calls to one expert. That is a plausible implementation bottleneck, not a profiled explanation or evidence that sparse computation intrinsically costs more.

## Learning curves

Validation NLL at steps 128 / 256 / 384 / 512:

- Routed three-pass: 6.535 / 6.353 / 6.261 / 6.223.
- Dense: 6.186 / 5.877 / 5.728 / 5.676.

Both continue improving through the final checkpoint, which is the selected checkpoint in all arms. This does not distinguish a longer-training benefit from an architectural limitation. No scaling run was launched.

## Frozen diagnostic protocol

Same 64 validation windows sampled from the originally declared validation windows (8,192 next-token targets), with no held-out test reuse. All intervention comparisons use the same batches and checkpoints. A cached-route no-op reproduces baseline logits exactly (maximum difference 0) in all three sparse arms. Checkpoint file hashes are unchanged after audit.

Two different lexical information paths exist in the implementation:

1. Direct exact token-presence indicators entering expert MLPs.
2. Token-dependent block selection and routing weights, using learned router embeddings and the fixed first-pass lexical-membership prior.

Removing the first path leaves token information in the second. It is not an experiment removing all token evidence. Cached routes retain their original token-dependent information and are controlled edge interventions, not a complete causal mediation decomposition.

## What the blocks currently use

| Frozen intervention | Three-pass NLL increase | One-pass NLL increase |
|---|---:|---:|
| Remove direct expert token indicators; retain cached block IDs/weights | +0.0099 | +0.3240 |
| Remove expert workspace reads; retain cached routes and residual state | +0.6453 | -0.0002 |
| Equal routing weights; retain cached block IDs | +0.0113 | +0.0063 |
| Zero learned router embeddings; recompute routes, preserve lexical prior | +0.4629 | +0.1712 |
| Zero router embeddings and direct expert token indicators; recompute routes, preserve lexical prior | +0.4743 | +0.3969 |

Three-pass baseline audit NLL is 6.2075, one-pass 6.1807, and train-unigram NLL 6.5426 on these same validation targets. These subset values are distinct from the original full validation and held-out test results.

Interpretation: the three-pass model is using blocks as workspace-conditioned transformations. Its token-dependent routing decisions are more consequential than its continuous routing-weight magnitudes or direct token-presence inputs. This is consistent with block identity acting as a learned representational code. It does not establish readable concepts, correct rules, or that explicit lexical inputs are globally unnecessary. The one-pass model relies much more on the direct token-input path, showing that additional passes changed how computation was distributed.

## Routing by pass

| Three-pass model | Pass 1 | Pass 2 | Pass 3 |
|---|---:|---:|---:|
| Executed blocks containing any of the three local tokens | 99.69% | 4.06% | 4.43% |
| Dispatch share of ten most-used blocks | 14.48% | 56.00% | 62.59% |
| Entropy-equivalent number of equally used blocks | 169.95 | 35.62 | 28.78 |

The first-pass lexical prior encourages distributed lexical access. Later passes specialize toward a much smaller set of repeatedly used blocks without usually reading a matching local token. Later blocks still receive latent workspace inputs and need not contain the current token to contribute usefully. Route concentration could represent useful specialization or a training bottleneck; dispatch counts alone cannot decide which.

All 192 blocks were used somewhere during training. That aggregate fact conceals this pass-specific concentration and does not establish broad semantic specialization. The validation subset contains only 219 positions whose current token is in the rare frequency bin, so rare-token conclusions would be premature.

## Next informative work

First characterize whether later-pass selection follows lexical identity, context, or task-relevant distinctions: controlled paraphrases, matched token changes, and selective block substitutions, with routing and value paths manipulated separately. A direct intervention replacing a frequently used block with a matched alternative would test functional specificity.

For a new training study, a useful question is whether late blocks should remain lexically anchored or instead receive explicit reusable concept inputs. Do not force repeated lexical access merely because later blocks ignore their token slots; workspace transformations may be exactly what composition requires. A jointly trained auxiliary grounding task or a controlled compositional task would test the intended semantics more directly than simply increasing next-token exposure.

Before treating wall time as an architectural disadvantage, profile and implement grouped expert dispatch as a separately versioned engineering comparison. No training-source changes, new source pins, or additional training were made in this investigation.
