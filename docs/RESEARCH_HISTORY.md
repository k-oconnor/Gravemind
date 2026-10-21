# Gravemind research history

The model family emerged from the atomic-block language experiments in the RBL research workspace on October 20 and 21, 2026. This history preserves both useful findings and failures. Original records are under `provenance/research/` and `provenance/results/`.

## Early atomic models

The original neural design used 192 blocks, explicit three-lag token indicators, sparse learned routing, a shared latent workspace and causal attention between passes. The 2,485,672-parameter broad-corpus version used a 5k BPE vocabulary, width-128 workspace, hidden width 32 and 32 ports per block.

The first small book-tokenizer pilot did not establish an advantage for recurrent sparse blocks over a dense control. The tokenizer was replaced with a broader train-only fitted BPE and training restarted. That fresh single-pass run was stopped by user direction after 260.3M targets, at validation NLL 4.6105.

Untrained extra passes initially hurt. Gradual second-pass training, restoring optimizer state and rehearsing single-pass behavior, reached NLL 4.5474 after another 111.4M targets. A subsequent four-then-eight-pass curriculum reached its strongest four-pass NLL at 4.5308. Eight passes learned but finished worse, at 4.5586. These models had accumulated more training than the later fresh-arm sweep.

## Matched fresh size and depth sweep

All six arms trained from fresh weights on 134,217,728 targets each. Depths within each size shared identical initial state and batch streams. Total exposure was 805.3M targets over about 7 hours 20 minutes of summed arm wall time. The corpus used the earlier 5k tokenizer.

| Parameters | One pass NLL | Two passes NLL | Four passes NLL |
| --- | ---: | ---: | ---: |
| 2,485,672 | 4.8344 | 4.9428 | 4.8202 |
| 9,842,632 | 4.4988 | 4.4112 | 4.4200 |

Increasing size improved loss at all three trained depths. At 9.84M parameters, two passes reduced perplexity by about 8.4% relative to one pass. Four passes took about 2.38 times as long as two and did not improve the weighted loss at that budget, although it improved book loss. All 192 blocks received dispatches in every pass.

These were equal target budgets with different compute. The result is one-seed evidence for useful recurrence at the larger size, rather than a general scaling law or architectural efficiency result.

The fixed-depth checkpoints remained depth-specific. The large two-pass checkpoint scored 6.275 / 4.411 / 5.400 NLL when evaluated at one / two / four passes. The large four-pass checkpoint scored 9.328 / 5.964 / 4.420. Increasing inference passes alone did not establish runtime scaling.

## Local block mechanisms

Frozen audits of the earlier best 2.49M four-pass checkpoint found identifiable local contributions. All-pass deletion of block 148 increased validation NLL by about 0.133; block 185 by about 0.053. Block 185 was frequently involved in comma-conditioned number continuations; block 148 in period-conditioned predictions. Other blocks affected subword joins such as `unf` to `ortunately`.

Those selected examples motivated controlled contextual contrasts. With matched final three token IDs and absolute positions, swapping block 185's later-pass outputs between amount and list contexts shifted formatting scores toward the donor category in 24 of 24 round-number prompts and 24 of 24 new-number prompts. Same-category swaps were much smaller. First-pass outputs matched exactly within pairs, locating the difference in later workspace-dependent computation.

The intact model distinguished the intended categories in only 6 of 12 nonround-number pairs, and still overpredicted number-grouping continuations in lists. Earlier comma/digit patterns remained confounded with the semantic descriptions. Block 148 showed little contextual transfer. The evidence supports a candidate context-sensitive formatting mechanism; abstract concepts and selective off-task preservation remain open.

These block labels belong to that particular checkpoint and tokenizer. The same numeric block ID in the 50k/1,536-block model does not inherit its meaning.

## Weighted logic replacement

Weighted Lukasiewicz DNF blocks were tested against matched sparse GELU controls. The first version failed effective clause coverage and operated largely in an affine regime. A repaired version covered every token at every lag, used anchored detectors, removed inactive DNF background writes and added sensitivity checks.

The repaired short screen still learned weakly: DNF one/four-pass NLL 6.7697 / 6.9155, matched GELU 6.5306 / 6.5599 at 8.39M targets per arm. Four passes lost to one in both families. The user deferred this branch. Preserve the result without treating it as a universal impossibility claim.

## Larger model

The 96.6M model combines more blocks, a wider workspace, Muon, RoPE, longer context, BF16 activations and a new 50k BPE. Those changes were deliberately bundled for an exploratory run; the experiment cannot attribute improvement to an individual component.

The eight-hour run was active at repository extraction. Its snapshots are in `provenance/results/atomic_big_rope_muon_50k_v1/`; read the registered external run for current state. Generated text and a complete evaluation should be assessed separately from declining validation loss.
