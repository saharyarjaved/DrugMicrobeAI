# Drug-Microbe AI

### Heterogeneous Graph Attention Network for Microbe–Drug Association Prediction

Drug-Microbe AI is a research-oriented deep learning system for predicting potential associations between **drugs and microorganisms** using **heterogeneous graph learning and graph attention**.

The project models drugs and microbes as different node types and learns their representations through a **Heterogeneous Graph Attention Network (HaGAT)**. An edge decoder then predicts the probability of an association between a drug–microbe pair.

---

## Key Features

* Heterogeneous graph representation
* Graph Attention-based learning
* Drug and microbe embeddings
* Neural link prediction
* Probability-based interaction prediction
* ROC-AUC and AUPRC evaluation
* Prediction history with authentication
* FastAPI backend
* Next.js + TypeScript frontend
* Experiment visualization

---

## Architecture

```text
Drug Features ──────┐
                    ▼
              Heterogeneous
                  Graph
                    │
                    ▼
              HaGAT Encoder
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
    Drug Embedding      Microbe Embedding
          │                   │
          └─────────┬─────────┘
                    ▼
              Edge Decoder
                    │
                    ▼
          Interaction Probability
```

---

## Dataset

Current processed dataset:

| Metric                | Value |
| --------------------- | ----: |
| Total records         | 8,080 |
| Unique drugs          | 1,380 |
| Unique microbes       |   180 |
| Positive interactions | 4,040 |
| Negative interactions | 4,040 |

---

## Model

The main components are:

* **PyTorch**
* **PyTorch Geometric**
* Heterogeneous Graph Attention
* Neural Edge Decoder
* Adam Optimizer

The model learns latent representations from both **node features and graph structure**.

---

## Evaluation

The evaluation pipeline calculates:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* AUPRC

Results are exported to:

```text
data/output/metrics.json
```

ROC and Precision–Recall curves are also generated for experimental analysis.

---

## API

Main backend endpoints:

```text
GET  /
GET  /drugs
GET  /microbes
GET  /dataset-stats
POST /predict
POST /history
GET  /history
DELETE /history
```

The API is implemented using **FastAPI**.

---

## Frontend

Built with:

* Next.js
* React
* TypeScript
* Tailwind CSS

The interface supports drug/microbe search, prediction, probability display, dataset statistics, experiment results, and prediction history.

---

## Project Structure

```text
DrugMicrobeAI/
├── data/
│   ├── raw/
│   ├── processed/
│   └── output/
├── saved_models/
├── src/
│   ├── api/
│   ├── auth/
│   ├── data/
│   ├── models/
│   └── training/
├── frontend/
├── experiments/
└── README.md
```

---

## Running Locally

### Backend

```powershell
.\.venv312\Scripts\Activate.ps1
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:3000
```

Backend:

```text
http://127.0.0.1:8000
```

---

## Research Direction

The project focuses on exploring how **heterogeneous graph attention** can be used for microbe–drug association prediction.

Future experiments include:

* GCN vs GAT vs HaGAT
* Ablation studies
* Cross-validation
* Cold-start evaluation
* Improved negative sampling
* Attention-based interpretability

---

## Research Integrity

All reported performance values should come directly from reproducible experiments.

Published results from other research are **not presented as results of this implementation**.

---

## License

This project is intended for research and educational purposes.
