# Federated block updates

Gravemind's proposed distributed-learning direction is to queue versioned block updates acquired on different machines and combine them into one functioning model. The queue and federation protocol are research proposals; current code trains a single local model.

## Shared interface

Workers start from a common model checkpoint, tokenizer, token-address layout, block IDs, workspace coordinates and router version. For the first experiment, freeze the shared attention, router and vocabulary head, and train only the block bank. This gives independent workers a stable interface while testing whether their updates remain useful after aggregation.

A block ID identifies a unit within a model version. It is not a universal semantic label. Changing vocabulary, address layout or workspace representations changes the compatibility problem even if the integer IDs stay the same.

## Update queue

Each queued update should carry the model identity, tokenizer/layout digest, block ID, base block version or hash, shared-interface version, worker identity, local training exposure and the weight delta. Keep enough metadata to distinguish an untouched block from one trained on a small number of examples.

The server groups compatible updates from the same base version. It can aggregate a batch, evaluate the resulting model on shared held-out tasks, and publish a new block version. Workers pull published versions between local training rounds. Stale updates need an explicit rejection, rebasing or downweighting policy; blindly adding their deltas can double-count or conflict with intervening learning.

Local Muon steps and aggregated weight deltas are not equivalent to a centralized Muon update. Define where momentum and Adam state live; do not average optimizer states as a substitute for a specified aggregation method.

## What the experiment must establish

Different data distributions can push a block toward incompatible behavior. More importantly, block outputs are interpreted through a shared learned workspace. The central question is whether the merged model preserves useful computation across worker domains.

Compare local models and the merged model on each worker domain, track update staleness, measure preservation of unrelated behavior, and record communication volume. Top-4 dispatch is per token: a worker handling many tokens may touch most blocks. Shared components can also dominate communication when they are allowed to adapt.

If freezing the shared interface works, allow slow shared-component adaptation with explicit interface epochs, then test whether queued updates survive those transitions. Only then consider asynchronous updates against a moving workspace.

## Relation to prior work

Federated mixture-of-experts systems already study selective expert synchronization and client-specific expert subsets. Relevant references include [FedMoE](https://arxiv.org/abs/2408.11304) and [FedMoE-DA](https://arxiv.org/abs/2411.02115). Gravemind's research interest is whether explicitly addressed, small neural blocks can retain useful functions as separately acquired updates are integrated. The generic combination of federation and experts is not a novelty claim.
