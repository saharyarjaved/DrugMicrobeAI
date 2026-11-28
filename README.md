# DrugMicrobeAI

## Hierarchical-HaGAT for Drug–Microbe Interaction Prediction

DrugMicrobeAI is a research-oriented heterogeneous graph learning project for predicting drug–microbe interaction links.

The current research benchmark evaluates GCN, GAT, heterogeneous GAT (HaGAT), and a two-stage Hierarchical-HaGAT architecture under a controlled 5-seed transductive edge-holdout protocol.

---

## Current Research Status

The canonical experiment contains:

- 2,471 unique source interaction pairs
- 1,379 drugs
- 175 microbial/biological-agent entities
- 1,730 positive training interactions
- 371 positive validation interactions
- 370 positive test interactions
- Balanced pseudo-negative pairs in each split
- 5 random seeds: 42, 52, 62, 72, 82
- 6 evaluated architectures
- 30 canonical model/seed results

Negative examples are constructed pseudo-negatives (unobserved pairs). They must not be interpreted as experimentally confirmed non-interactions.

The task is transductive edge prediction rather than cold-start prediction.

Detailed reproducibility information is available in:

`docs/REPRODUCIBILITY.md`

---

## Benchmark Split

| Split | Total | Positive | Pseudo-negative |
|---|---:|---:|---:|
| Train | 3,460 | 1,730 | 1,730 |
| Validation | 742 | 371 | 371 |
| Test | 740 | 370 | 370 |

Integrity checks confirm:

- train/validation pair overlap = 0
- train/test pair overlap = 0
- validation/test pair overlap = 0
- source duplicate pairs = 0
- source conflicting labels = 0
- pseudo-negative overlap with known positives = 0
- validation/test positive leakage into training graph = 0

---

## Models

### GCN

Two-layer graph convolution baseline.

### GAT

Two-layer multi-head graph attention baseline.

### HaGAT

Heterogeneous graph attention model operating on drug and microbe node types.

### Hierarchical-HaGAT

The primary hierarchical architecture uses:

1. Initial type-specific node projections
2. Level-1 cross-type graph attention
3. Learned relation fusion
4. A second message-passing stage
5. Final relation-aware fusion
6. A shared neural edge decoder

The hierarchy here refers to the staged message-passing/fusion design. It should not be interpreted as a biological taxonomy.

### Ablations

Two architectural ablations are evaluated:

- Hierarchical-HaGAT without learned relation attention
- Hierarchical-HaGAT without the second message-passing stage

---

## Experimental Protocol

All models are evaluated using the same canonical train/validation/test split.

Training uses only the training graph for message passing.

Model selection is based on validation performance.

The test set remains locked until final evaluation.

Each model is evaluated with five random seeds:

```text
42
52
62
72
82
