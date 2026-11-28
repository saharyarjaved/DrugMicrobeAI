
<div align="center">

# 🧬 DrugMicrobeAI

### Hierarchical-HaGAT for Drug–Microbe Interaction Prediction

**An AI-powered heterogeneous graph learning framework for predicting potential drug–microbe interactions.**

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Graph Learning](https://img.shields.io/badge/Graph-Learning-8A2BE2?style=for-the-badge)](#)
[![Research](https://img.shields.io/badge/Project-Research-00A67D?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-Research%20In%20Progress-orange?style=for-the-badge)](#)

<br/>

**Artificial Intelligence · Bioinformatics · Graph Neural Networks · Computational Biology**

<br/>

[🌐 Live Portfolio](https://saharyarjaved-cs1f7i2fm-saharyar-javeds-projects.vercel.app/) 
&nbsp; | &nbsp;
[💻 GitHub](https://github.com/saharyarjaved)

</div>

---

## 🔬 About The Project

**DrugMicrobeAI** is a research-oriented artificial intelligence project focused on predicting potential interactions between drugs and microbial or biological-agent entities using heterogeneous graph neural networks.

The project investigates how graph representation learning and multi-stage attention mechanisms can capture complex relationships between different biological entity types.

At its core is **Hierarchical-HaGAT**, a hierarchical heterogeneous graph attention architecture designed to learn meaningful representations through multiple stages of cross-type message passing and relation fusion.

The research benchmark compares conventional graph learning models against heterogeneous and hierarchical architectures under a controlled experimental protocol.

### 🎯 Research Objectives

- Predict potential drug–microbe interaction links.
- Explore heterogeneous graph representation learning.
- Investigate multi-head graph attention mechanisms.
- Evaluate hierarchical message passing and relation fusion.
- Compare conventional and heterogeneous graph architectures.
- Establish a reproducible multi-seed experimental benchmark.

---

## 🌐 Live Demo & Portfolio

<div align="center">

### Explore My Portfolio

[![Live Portfolio](https://img.shields.io/badge/🚀_VISIT_LIVE_PORTFOLIO-00A67D?style=for-the-badge&logo=vercel&logoColor=white)](https://saharyarjaved-cs1f7i2fm-saharyar-javeds-projects.vercel.app/)

**Explore my portfolio, technical background, and research projects.**

[Visit Portfolio →](https://saharyarjaved-cs1f7i2fm-saharyar-javeds-projects.vercel.app/)

</div>

---

## 📊 Research Benchmark

<div align="center">

| Research Metric | Dataset Statistics |
|:---|---:|
| Unique Interaction Pairs | **2,471** |
| Drug Entities | **1,379** |
| Microbial / Biological-Agent Entities | **175** |
| Positive Training Interactions | **1,730** |
| Positive Validation Interactions | **371** |
| Positive Test Interactions | **370** |
| Random Seeds | **5** |
| Evaluated Architectures | **6** |
| Canonical Model/Seed Results | **30** |

</div>

### Dataset Distribution

| Split | Total Samples | Positive | Pseudo-Negative |
|:---|---:|---:|---:|
| Training | 3,460 | 1,730 | 1,730 |
| Validation | 742 | 371 | 371 |
| Testing | 740 | 370 | 370 |
| **Total** | **4,942** | **2,471** | **2,471** |

> **Important:** Negative examples are constructed pseudo-negatives representing unobserved drug–microbe pairs. They are not experimentally confirmed non-interactions.

---

## 🧠 Model Architectures

The benchmark evaluates six model configurations across five random seeds.

### 1. GCN — Graph Convolutional Network

A two-layer graph convolutional baseline designed to learn node representations through neighborhood aggregation.

### 2. GAT — Graph Attention Network

A two-layer multi-head graph attention model that assigns different importance weights to neighboring nodes.

### 3. HaGAT — Heterogeneous Graph Attention Network

A heterogeneous graph learning architecture designed to process different node types and cross-type relationships.

### 4. Hierarchical-HaGAT ⭐

The primary research architecture.

It introduces a multi-stage message-passing and relation-fusion framework.

**Architecture components:**

1. Type-specific initial node projections.
2. Level-1 cross-type graph attention.
3. Learned relation attention and fusion.
4. Second-stage message passing.
5. Final relation-aware representation fusion.
6. Shared neural edge decoder.

The hierarchical design aims to learn progressively refined representations of drug and microbial entities.

### 5. Hierarchical-HaGAT Without Learned Relation Attention

An ablation experiment designed to investigate the contribution of learned relation attention.

### 6. Hierarchical-HaGAT Without Second Message-Passing Stage

An ablation experiment designed to evaluate the contribution of the second hierarchical message-passing stage.

---

## 🏗️ Hierarchical-HaGAT Architecture

<div align="center">

```mermaid
flowchart TD
    A["Drug Nodes"] --> C["Type-Specific Projections"]
    B["Microbe Nodes"] --> C

    C --> D["Level-1 Cross-Type Graph Attention"]
    D --> E["Learned Relation Fusion"]
    E --> F["Second Message-Passing Stage"]
    F --> G["Final Relation-Aware Fusion"]
    G --> H["Shared Neural Edge Decoder"]
    H --> I["Drug-Microbe Interaction Prediction"]

    style A fill:#2563eb,color:#fff
    style B fill:#16a34a,color:#fff
    style E fill:#7c3aed,color:#fff
    style G fill:#7c3aed,color:#fff
    style I fill:#0891b2,color:#fff
```

</div>

*Note: The hierarchy refers to staged message passing and representation fusion, not biological taxonomy.*

---

## ⚙️ Experimental Methodology

The benchmark follows a controlled transductive edge-holdout evaluation protocol.

### Experimental Design

- A canonical interaction dataset is used across all evaluated models.
- All models share the same train, validation, and test splits.
- Training uses only the training graph for message passing.
- Validation performance determines model selection.
- The test set remains locked until final evaluation.
- Five independent random seeds are used.

### Random Seeds

```python
SEEDS = [42, 52, 62, 72, 82]
```

### Evaluation Protocol

| Component | Experimental Setting |
|:---|:---|
| Learning Task | Link Prediction |
| Graph Setting | Heterogeneous Graph |
| Evaluation Type | Transductive |
| Data Splitting | Edge Holdout |
| Model Selection | Validation Performance |
| Final Evaluation | Locked Test Set |
| Repetitions | 5 Random Seeds |

### Dataset Integrity Checks

- [x] No train-validation pair overlap.
- [x] No train-test pair overlap.
- [x] No validation-test pair overlap.
- [x] No duplicate source interaction pairs.
- [x] No conflicting source labels.
- [x] No pseudo-negative overlap with known positives.
- [x] No validation/test positive leakage into the training graph.

---

## 📈 Evaluation Metrics

The models are intended to be evaluated using standard binary link-prediction metrics.

| Metric | Purpose |
|:---|:---|
| ROC-AUC | Ranking performance across classification thresholds |
| PR-AUC | Precision-recall performance |
| Accuracy | Overall classification accuracy |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify positive interactions |
| F1-Score | Balance between precision and recall |

*Numerical performance results will be reported after completion and verification of canonical experiments.*

---

## 💻 Technology Stack

| Technology | Application |
|:---|:---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| PyTorch Geometric / DGL | Graph neural network implementation |
| NetworkX | Graph construction and analysis |
| Scikit-learn | Evaluation and machine learning utilities |
| RDKit | Chemical structure processing |
| NumPy | Numerical computation |
| Pandas | Dataset processing |

---

## 📁 Project Structure

```text
DrugMicrobeAI/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── models/
│   ├── gcn.py
│   ├── gat.py
│   ├── hagat.py
│   ├── hierarchical_hagat.py
│   └── ablations/
│
├── experiments/
│   ├── train.py
│   ├── evaluate.py
│   └── configs/
│
├── results/
│   ├── metrics/
│   ├── checkpoints/
│   └── figures/
│
├── docs/
│   └── REPRODUCIBILITY.md
│
├── notebooks/
│
├── requirements.txt
│
└── README.md
```

*This represents the intended logical organization; adjust paths to match the actual repository.*

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/saharyarjaved/DrugMicrobeAI.git
```

### 2. Navigate to the Project

```bash
cd DrugMicrobeAI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Experiments

Use the actual training and evaluation entry points provided in the repository.

---

## 🔁 Reproducibility

Reproducibility is a central part of this research project.

The canonical benchmark uses:

- Fixed dataset splits.
- Five predefined random seeds.
- Consistent evaluation protocols.
- Validation-based model selection.
- Locked test-set evaluation.
- Dataset integrity verification.

For detailed experimental configurations, dataset processing, split construction, and reproducibility information, see:

📄 **[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**

---

## ⚠️ Research Limitations

1. The task is transductive link prediction, not cold-start prediction.
2. Pseudo-negative samples represent unobserved pairs, not confirmed biological negatives.
3. Computational predictions require independent experimental validation.
4. Benchmark performance alone does not establish clinical or biological effectiveness.
5. Results should be interpreted within the scope of the available dataset and experimental protocol.

---

## 🔭 Future Research Directions

- Improve heterogeneous graph representation learning.
- Investigate more expressive relation-aware attention mechanisms.
- Explore molecular and microbial feature integration.
- Evaluate generalization under cold-start settings.
- Investigate explainable AI for predicted interactions.
- Validate promising predictions using independent biological evidence.
- Extend the benchmark with additional datasets.

---

## 👨‍💻 Researcher

<div align="center">

### Saharyar Javed

**AI & Machine Learning | Graph Neural Networks | Bioinformatics**

Research interests include artificial intelligence, deep learning, heterogeneous graph learning, and computational biology.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-saharyarjaved-181717?style=for-the-badge&logo=github)](https://github.com/saharyarjaved)

[![Portfolio](https://img.shields.io/badge/Portfolio-Live-00A67D?style=for-the-badge&logo=vercel)](https://saharyarjaved-cs1f7i2fm-saharyar-javeds-projects.vercel.app/)

</div>

---

## 📜 License

A license has not yet been specified for this repository.

---

<div align="center">

# 🧬 DrugMicrobeAI

### Advancing Biomedical Discovery Through Graph Intelligence.

*Learning complex biological relationships, one interaction at a time.*

<br/>

⭐ **If you find this research interesting, consider starring the repository.**

<br/>

**Built with Python, PyTorch, and a passion for AI-driven research.**

</div>
