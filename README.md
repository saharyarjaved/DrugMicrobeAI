Markdown<div align="center">

# 🧬 Drug-Microbe AI 💊✨
### *Advanced Heterogeneous Graph Attention Network (HaGAT) for Biomedical Link Prediction*

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Geometric-red?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch-geometric.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-005571?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-Frontend-black?style=for-the-badge&logo=next.js&logoColor=white)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

</div>

---

## 📌 Quick Navigation
- [🌟 Overview](#-overview)
- [📊 Dataset Statistics](#-dataset-statistics)
- [🏗️ System Architecture & Workflow](#️-system-architecture--workflow)
- [🖥️ Key Dashboard Features](#️-key-dashboard-features)
- [🛠️ Tech Stack](#️-tech-stack)
- [📈 Model Performance & Evaluation](#-model-performance--evaluation)
- [🔌 API Endpoints](#-api-endpoints)
- [🚀 Getting Started & Local Installation](#-getting-started--local-installation)
- [🔬 Research Direction & Future Work](#-research-direction--future-work)
- [🛡️ Research Integrity](#️-research-integrity)

---

## 🌟 Overview

> **Drug-Microbe AI** 🔬 is a cutting-edge, research-oriented deep learning system engineered to uncover complex, hidden associations between pharmacological drugs and human microbial strains 🦠. 

By modeling biomedical entities as a multi-relational heterogeneous graph, the platform employs **Heterogeneous Graph Attention Networks (HaGAT)** 🧠 to capture high-order structural topologies and semantic feature interactions, enabling high-precision link prediction ⚡.

---

## 📊 Dataset Statistics

The system trains and evaluates on a robust, multi-source curated biomedical interaction dataset:

| Metric 📈 | Value 🔢 | Description 📝 |
| :--- | :--- | :--- |
| **Total Records** | **8,080** | Total interaction pairs modeled in the network tensor |
| **Unique Drugs** | **1,380** | Distinct pharmaceutical compounds indexed from database 💊 |
| **Unique Microbes** | **180** | Distinct microbial strains and species 🦠 |
| **Positive Interactions** | **4,040** | Experimentally validated drug-microbe associations ✅ |
| **Negative Interactions** | **4,040** | Balanced non-associated pairs for binary classification ⚖️ |

---

## 🏗️ System Architecture & Workflow

```text
  [ Drug Features & Structures ] ────────┐
                                         ▼
                             [ Heterogeneous Graph ] 🌐
                                         │
                                         ▼
                             [ HaGAT Encoder Module ] 🧠
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
               [ Drug Embeddings ]             [ Microbe Embeddings ]
                         │                               │
                         └───────────────┬───────────────┘
                                         ▼
                             [ Neural Edge Decoder ] ⚡
                                         │
                                         ▼
                        [ Interaction Probability ] 🎯 (e.g., 64.9%)
🖥️ Key Dashboard Features🔍 Interactive Prediction Console: Test custom drug-microbe pairs with real-time probability readouts and dynamic confidence gauges.📊 Evaluation Dashboard: Live visualization of core deep learning metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, AUPRC).🕸️ Interactive Network Visualizer: Spatial canvas rendering clustered biomedical node embeddings and relational edges.🔬 Model Comparison Suite: Comparative benchmarking panels analyzing GCN vs. GAT vs. HaGAT performance.🔒 Prediction History & Logs: Secure session tracking logging past queries and inference outputs.🛠️ Tech Stack⚙️ Backend CoreLanguage & API: Python 3.12+, FastAPI, Uvicorn ⚡Deep Learning Engine: PyTorch, PyTorch Geometric (PyG) 🔥Data & Chemistry: Pandas, NumPy, Scikit-learn, NetworkX, RDKit 🧪💻 Frontend ClientFramework: Next.js, React, TypeScript ⚛️Styling & Design: Tailwind CSS 🎨Data Visualization: Recharts & Custom Canvas Renderers 📈📈 Model Performance & EvaluationThe rigorous cross-validation evaluation pipeline calculates and exports key statistical metrics:Core Metrics: Accuracy (70.58%), Precision (73.59%), Recall (64.29%), F1 Score (68.60%), ROC-AUC (77.97%), and AUPRC (74.12%) 🎯.Artifact Export: Automated dumping of confusion matrices, ROC/PR coordinate plots into data/output/metrics.json 📂.🔌 API Endpoints ReferenceMethod 🛠️Endpoint 🔗Description 📋GET/API health and system status check 🟢GET/drugsFetch indexed drug repository ($N=1,380$) 💊GET/microbesFetch indexed microbe repository ($N=180$) 🦠GET/dataset-statsRetrieve real-time graph tensor counts 📊POST/predictExecute real-time HaGAT inference engine ⚡POST/historySave query logs and inference results 💾GET/historyRetrieve user prediction history logs 📜DELETE/historyPurge user session history logs 🗑️🚀 Getting Started & Local InstallationPrerequisites 📋Ensure you have Python 3.12+ 🐍 and Node.js & npm 📦 installed on your machine.1️⃣ Backend SetupBash# Clone repository & navigate to root directory
cd DrugMicrobeAI

# Activate Python virtual environment
.\.venv312\Scripts\Activate.ps1  # For Windows PowerShell
# source .venv312/bin/activate    # For macOS/Linux

# Install required dependencies
pip install torch torch-geometric fastapi uvicorn pandas numpy scikit-learn networkx

# Run FastAPI backend server
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
2️⃣ Frontend SetupBash# Navigate to frontend dashboard directory
cd frontend

# Install Node modules
npm install

# Run Next.js development server
npm run dev
🌐 Access URLs:Frontend UI Dashboard: http://localhost:3000Backend Interactive Docs: http://127.0.0.1:8000/docs🔬 Research Direction & Future RoadmapThis repository acts as an active experimental testbed for graph-based bioinformatics. Planned expansions include:Comparative Benchmarking: Extensive performance analysis across GCN, GAT, and HaGAT architectures 📊.Ablation Studies: Measuring the direct impact of attention head configurations on sparse networks 🔍.Cold-Start Evaluation: Handling novel pharmaceutical compounds with zero pre-existing neighbor interactions ❄️.Attention Interpretability: Visualizing multi-head attention weights to provide biochemical explanations 🧠.🛡️ Research IntegrityNote: All reported performance values and benchmark metrics derive exclusively from local experiments executed within this codebase. External literature results are referenced strictly for academic and comparative context.📜 LicenseDistributed under the MIT License. Designed exclusively for academic research, computational biology studies, and educational empowerment 🎓.
