# Gravemind

<p align="center">
  <img src="badge.jpg" alt="Gravemind emblem" width="640">
</p>

Gravemind is a research model built from small neural blocks with explicit token inputs, learned sparse routing, and repeated computation through a shared workspace. Kevin named the model family on October 21, 2026 and requested its separation from the RBL research repository.

The current model has **96.6M parameters**, **1,536 blocks**, top-4 routing, two shared passes, eight-head RoPE attention, and a **50,000-token byte-level BPE** vocabulary. Workspace width and training context are both 512. Hidden matrices use Muon; routing, embeddings, the vocabulary head and biases use AdamW.

The broader research objective is to learn knowledge through experience, validate what it does through interventions, and compose it into stronger reasoning and action. Current results establish language-model learning and some local computational mechanisms. Reusable concepts and distributed knowledge integration remain research questions.

## Start here

- [Pinned context](docs/CONTEXT.md): goals, decisions, current model and operational constraints.
- [Research history](docs/RESEARCH_HISTORY.md): successful experiments, negative results and interpretability findings.
- [Federated block updates](docs/FEDERATED_DESIGN.md): the proposed queue and unresolved compatibility questions.
- [Repository separation](docs/MIGRATION.md): code provenance, artifact locations and active-run handling.
- [Agent instructions](AGENTS.md): source approval, checkpoints and evidence discipline.

## Use the repository

In the existing validated Python environment:

```powershell
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
python experiments/status.py
```

The tests also work without installation because they add this repository's `src` directory to their import path. CUDA tests run when a GPU is available.

```python
from gravemind import Gravemind

model = Gravemind()
# logits, routing_balance = model(token_ids, rounds=2)
```

## Data and training

Datasets and checkpoints stay outside Git. Copy `artifacts/local_paths.example.json` to `artifacts/local_paths.json` and set the local data and legacy-run directories. `GRAVEMIND_DATA_ROOT` overrides the data location. Dataset contents are verified against hashes in each run configuration.

The eight-hour 96.6M run that began October 21 remains in its original directory so its approved source and checkpoints stay intact. `python experiments/status.py` reads its live status through the local artifact binding. Historical results are copied under `provenance/`; their status is a snapshot.

New training uses `experiments/source_consistency.py` and an approved Gravemind source manifest. The active approval registry starts empty: the original run's approval applies to its original source identity. An unapproved specification is provided in `experiments/source_pins/gravemind_96m_v1.spec.json`.

Checkpoint policy: overwrite one resumable checkpoint every **30 minutes**, plus a final save on completion or clean stop. Best validation scores stay in metrics; weight snapshots do not accumulate.

## Current findings

At 134.2M training targets per arm, the previous 9.84M two-pass model reached validation NLL **4.411**, compared with **4.499** for one pass and **4.420** for four. Those runs used the earlier 5k vocabulary. Raw NLL across the vocabulary change is not comparable; the 50k run also reports bits per byte.

Fixed-depth models currently depend on their trained pass count. Simply adding inference passes degrades their predictions. The proposed federated update queue has not been implemented.

Muon third-party code retains its original MIT license. See [NOTICE](NOTICE.md) for licensing provenance.
