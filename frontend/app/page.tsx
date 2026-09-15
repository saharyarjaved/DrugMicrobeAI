"use client";

import { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";

const DrugMicrobeGraph = dynamic(
  () => import("../components/DrugMicrobeGraph"),
  { ssr: false }
);

const API_URL =
  process.env.NEXT_PUBLIC_API_URL ||
  "https://drugmicrobeai.onrender.com";

type Item = { id: number; name: string };

type Prediction = {
  prediction?: string;
  probability?: number;
  probability_percent?: number;
  confidence?: number;
  interaction?: boolean;
  explanation?: {
    type?: string;
    drug_neighbors?: { id: number; name: string }[];
    microbe_neighbors?: { id: number; name: string }[];
    common_neighbors?: { id: number; name: string }[];
    drug_neighbor_count?: number;
    microbe_neighbor_count?: number;
    common_neighbor_count?: number;
  };
  detailed_explanation?: {
    summary?: string;
    attention_weights?: Record<string, number>;
    pathway_analysis?: string[];
  };
};

type Metrics = {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  auprc?: number;
};

type Evaluation = {
  model?: string;
  dataset?: string;
  metrics?: Metrics;
};

type Comparison = {
  title?: string;
  description?: string;
  models?: { GCN?: Metrics; GAT?: Metrics; HaGAT?: Metrics };
};

type DatasetStats = {
  dataset?: string;
  total_records?: number;
  unique_drugs?: number;
  unique_microbes?: number;
  positive_interactions?: number | null;
  negative_interactions?: number | null;
};

type HistoryItem = {
  id: number;
  drug_name: string;
  microbe_name: string;
  prediction: number;
  created_at: string;
};

type EvaluationFiles = {
  confusion_matrix?: { available?: boolean; url?: string };
  roc_curve?: { available?: boolean; url?: string };
};

function pct(v?: number) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return `${(v <= 1 ? v * 100 : v).toFixed(2)}%`;
}

function metric(v?: number) {
  if (typeof v !== "number" || !Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v <= 1 ? v : v / 100));
}

function shortName(value: string, max = 42) {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

export default function Home() {
  const [drugs, setDrugs] = useState<Item[]>([]);
  const [microbes, setMicrobes] = useState<Item[]>([]);
  const [drugQuery, setDrugQuery] = useState("");
  const [microbeQuery, setMicrobeQuery] = useState("");
  const [selectedDrug, setSelectedDrug] = useState<Item | null>(null);
  const [selectedMicrobe, setSelectedMicrobe] = useState<Item | null>(null);

  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [evaluationFiles, setEvaluationFiles] =
    useState<EvaluationFiles | null>(null);

  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [error, setError] = useState("");

  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const [activeSection, setActiveSection] = useState("overview");

  useEffect(() => {
    const load = async () => {
      try {
        const [d, m, s, e, c, f] = await Promise.all([
          fetch(`${API_URL}/drugs`),
          fetch(`${API_URL}/microbes`),
          fetch(`${API_URL}/dataset-stats`),
          fetch(`${API_URL}/evaluation`),
          fetch(`${API_URL}/comparison`),
          fetch(`${API_URL}/evaluation-files`),
        ]);

        if (d.ok) setDrugs(await d.json());
        if (m.ok) setMicrobes(await m.json());
        if (s.ok) setDatasetStats(await s.json());
        if (e.ok) setEvaluation(await e.json());
        if (c.ok) setComparison(await c.json());
        if (f.ok) setEvaluationFiles(await f.json());
      } catch (err) {
        console.error(err);
        setError("Research API is unreachable. Check the FastAPI service.");
      }
    };

    load();
  }, []);

  useEffect(() => {
    const loadHistory = async () => {
      const token = localStorage.getItem("drugMicrobeAuthToken");
      if (!token) return;

      setHistoryLoading(true);
      try {
        const response = await fetch(`${API_URL}/history`, {
          headers: { Authorization: `Bearer ${token}` },
        });

        if (!response.ok) return;

        const data = await response.json();
        setHistory(Array.isArray(data.history) ? data.history : []);
      } finally {
        setHistoryLoading(false);
      }
    };

    loadHistory();
  }, []);

  const filteredDrugs = useMemo(() => {
    const q = drugQuery.trim().toLowerCase();
    return drugs
      .filter((x) => !q || x.name.toLowerCase().includes(q))
      .slice(0, 8);
  }, [drugs, drugQuery]);

  const filteredMicrobes = useMemo(() => {
    const q = microbeQuery.trim().toLowerCase();
    return microbes
      .filter((x) => !q || x.name.toLowerCase().includes(q))
      .slice(0, 8);
  }, [microbes, microbeQuery]);

  const runPrediction = async () => {
    if (!selectedDrug || !selectedMicrobe) {
      setError("Select one drug and one microorganism before prediction.");
      return;
    }

    setPredictionLoading(true);
    setPrediction(null);
    setError("");

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization:
            `Bearer ${localStorage.getItem("drugMicrobeAuthToken") ?? ""}`,
        },
        body: JSON.stringify({
          drug_id: selectedDrug.id,
          microbe_id: selectedMicrobe.id,
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setPrediction(data);

      const token = localStorage.getItem("drugMicrobeAuthToken");
      const probability =
        typeof data.probability === "number"
          ? data.probability
          : Number(data.probability_percent ?? 0) / 100;

      if (token && Number.isFinite(probability)) {
        const historyResponse = await fetch(`${API_URL}/history`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${token}`,
          },
          body: JSON.stringify({
            drug_id: selectedDrug.id,
            microbe_id: selectedMicrobe.id,
            drug_name: selectedDrug.name,
            microbe_name: selectedMicrobe.name,
            prediction: probability,
          }),
        });

        if (historyResponse.ok) {
          const h = await historyResponse.json();
          setHistory((old) => [
            {
              id: h.history_id ?? Date.now(),
              drug_name: selectedDrug.name,
              microbe_name: selectedMicrobe.name,
              prediction: probability,
              created_at: new Date().toISOString(),
            },
            ...old,
          ]);
        }
      }

      document
        .getElementById("prediction")
        ?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setPredictionLoading(false);
    }
  };

  const clearHistory = async () => {
    const token = localStorage.getItem("drugMicrobeAuthToken");
    if (!token) {
      setHistory([]);
      return;
    }

    const response = await fetch(`${API_URL}/history`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${token}` },
    });

    if (response.ok) setHistory([]);
  };

  const predictionProbability =
    typeof prediction?.probability === "number"
      ? metric(prediction.probability)
      : metric(prediction?.probability_percent);

  const predictionLabel =
    prediction?.prediction ??
    (predictionProbability >= 0.5 ? "Interaction" : "No interaction");

  const comparisonRows = [
    ["Accuracy", "accuracy"],
    ["Precision", "precision"],
    ["Recall", "recall"],
    ["F1 score", "f1"],
    ["ROC-AUC", "roc_auc"],
  ] as const;

  const nav = [
    ["overview", "Overview"],
    ["dataset", "Dataset"],
    ["network", "Network"],
    ["prediction", "Prediction"],
    ["evaluation", "Evaluation"],
    ["comparison", "Model comparison"],
    ["history", "Prediction history"],
  ];

  return (
    <main className="research-shell">
      <aside className="research-sidebar">
        <div className="brand-block">
          <div className="brand-mark">DM</div>
          <div>
            <div className="brand-title">DrugMicrobeAI</div>
            <div className="brand-subtitle">Research interface</div>
          </div>
        </div>

        <div className="sidebar-rule" />

        <div className="sidebar-label">Study sections</div>
        <nav className="research-nav">
          {nav.map(([id, label]) => (
            <a
              key={id}
              href={`#${id}`}
              className={activeSection === id ? "nav-active" : ""}
              onClick={() => setActiveSection(id)}
            >
              <span className="nav-index">
                {String(nav.findIndex((x) => x[0] === id) + 1).padStart(2, "0")}
              </span>
              {label}
            </a>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <div>
            <div className="status-title">API endpoint</div>
            <div className="status-value">{API_URL.replace(/^https?:\/\//, "")}</div>
          </div>
        </div>
      </aside>

      <section className="research-main">
        <header className="research-header">
          <div>
            <div className="eyebrow">Computational biology · Link prediction</div>
            <h1>Drug–Microbe Interaction Analysis</h1>
            <p>
              A research-oriented interface for heterogeneous graph learning,
              interaction prediction, and reproducible model evaluation.
            </p>
          </div>
          <div className="header-meta">
            <span className="meta-chip">HaGAT</span>
            <span className="meta-chip">Graph neural network</span>
            <span className="meta-chip">Seed 42</span>
          </div>
        </header>

        {error && (
          <div className="research-alert">
            <strong>Backend notice</strong>
            <span>{error}</span>
            <button onClick={() => setError("")}>Dismiss</button>
          </div>
        )}

        <section id="overview" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">01 · Overview</div>
              <h2>Study at a glance</h2>
            </div>
            <div className="section-note">Live values are read from the API.</div>
          </div>

          <div className="stat-grid">
            <Stat label="Records" value={datasetStats?.total_records} />
            <Stat label="Drug entities" value={datasetStats?.unique_drugs} />
            <Stat label="Microorganisms" value={datasetStats?.unique_microbes} />
            <Stat
              label="Observed interactions"
              value={datasetStats?.positive_interactions}
            />
          </div>

          <div className="method-card">
            <div>
              <div className="section-kicker">Research pipeline</div>
              <h3>Heterogeneous link prediction</h3>
              <p>
                Drug and microorganism entities are represented as distinct
                node types. The model learns node representations from graph
                structure and scores candidate drug–microbe links.
              </p>
            </div>
            <div className="pipeline">
              <Pipeline n="01" label="Entities" />
              <span>→</span>
              <Pipeline n="02" label="Heterogeneous graph" />
              <span>→</span>
              <Pipeline n="03" label="GNN / attention" />
              <span>→</span>
              <Pipeline n="04" label="Link score" />
            </div>
          </div>
        </section>

        <section id="dataset" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">02 · Dataset</div>
              <h2>Dataset composition</h2>
            </div>
            <div className="section-note">
              {datasetStats?.dataset ?? "Dataset metadata unavailable"}
            </div>
          </div>

          <div className="dataset-layout">
            <div className="panel">
              <div className="panel-title">Entity inventory</div>
              <div className="inventory-row">
                <span>Drug nodes</span>
                <strong>{datasetStats?.unique_drugs?.toLocaleString() ?? "—"}</strong>
              </div>
              <div className="inventory-row">
                <span>Microorganism nodes</span>
                <strong>{datasetStats?.unique_microbes?.toLocaleString() ?? "—"}</strong>
              </div>
              <div className="inventory-row">
                <span>Positive interactions</span>
                <strong>
                  {datasetStats?.positive_interactions?.toLocaleString() ?? "—"}
                </strong>
              </div>
              <div className="inventory-row">
                <span>Negative examples</span>
                <strong>
                  {datasetStats?.negative_interactions?.toLocaleString() ?? "—"}
                </strong>
              </div>
            </div>

            <div className="panel">
              <div className="panel-title">Candidate selection</div>
              <div className="selector-grid">
                <EntitySelector
                  label="Drug"
                  value={drugQuery}
                  placeholder="Search drug entity…"
                  items={filteredDrugs}
                  selected={selectedDrug}
                  onChange={setDrugQuery}
                  onSelect={(x) => {
                    setSelectedDrug(x);
                    setDrugQuery(x.name);
                  }}
                />
                <EntitySelector
                  label="Microorganism"
                  value={microbeQuery}
                  placeholder="Search microorganism…"
                  items={filteredMicrobes}
                  selected={selectedMicrobe}
                  onChange={setMicrobeQuery}
                  onSelect={(x) => {
                    setSelectedMicrobe(x);
                    setMicrobeQuery(x.name);
                  }}
                />
              </div>
              <div className="selection-summary">
                <span>{selectedDrug ? shortName(selectedDrug.name) : "No drug selected"}</span>
                <span className="relation-arrow">×</span>
                <span>
                  {selectedMicrobe
                    ? shortName(selectedMicrobe.name)
                    : "No microorganism selected"}
                </span>
              </div>
            </div>
          </div>
        </section>

        <section id="network" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">03 · Network</div>
              <h2>Heterogeneous interaction network</h2>
            </div>
            <div className="section-note">Search nodes; click to inspect local connectivity.</div>
          </div>

          <DrugMicrobeGraph
            selectedDrugId={selectedDrug?.id}
            selectedMicrobeId={selectedMicrobe?.id}
          />
        </section>

        <section id="prediction" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">04 · Prediction</div>
              <h2>Candidate link inference</h2>
            </div>
            <button
              className="primary-research-button"
              disabled={predictionLoading || !selectedDrug || !selectedMicrobe}
              onClick={runPrediction}
            >
              {predictionLoading ? "Running inference…" : "Run HaGAT inference"}
            </button>
          </div>

          <div className="prediction-grid">
            <div className="panel prediction-input-panel">
              <div className="panel-title">Query pair</div>
              <div className="query-entity">
                <span className="entity-badge drug-badge">D</span>
                <div>
                  <div className="query-label">Drug</div>
                  <strong>{selectedDrug?.name ?? "Select a drug above"}</strong>
                </div>
              </div>
              <div className="query-link">INTERACTS WITH</div>
              <div className="query-entity">
                <span className="entity-badge microbe-badge">M</span>
                <div>
                  <div className="query-label">Microorganism</div>
                  <strong>{selectedMicrobe?.name ?? "Select a microorganism above"}</strong>
                </div>
              </div>
            </div>

            <div className="panel result-panel">
              <div className="panel-title">Model output</div>
              {prediction ? (
                <div className="prediction-result">
                  <div className="result-topline">
                    <span className={predictionProbability >= 0.5 ? "result-positive" : "result-negative"}>
                      {predictionLabel}
                    </span>
                    <span className="result-model">HaGAT</span>
                  </div>
                  <div className="probability-number">
                    {(predictionProbability * 100).toFixed(2)}<span>%</span>
                  </div>
                  <div className="probability-track">
                    <div style={{ width: `${predictionProbability * 100}%` }} />
                  </div>
                  <div className="result-foot">
                    <span>Predicted interaction probability</span>
                    <strong>
                      {predictionProbability >= 0.5 ? "Positive class" : "Negative class"}
                    </strong>
                  </div>

                  {prediction.detailed_explanation?.summary && (
                    <div className="explanation-box">
                      <div className="panel-title">Model explanation</div>
                      <p>{prediction.detailed_explanation.summary}</p>
                    </div>
                  )}
                </div>
              ) : (
                <div className="empty-result">
                  <div className="empty-symbol">∅</div>
                  <strong>No inference recorded</strong>
                  <span>Select a pair and run the model to inspect its score.</span>
                </div>
              )}
            </div>
          </div>
        </section>

        <section id="evaluation" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">05 · Evaluation</div>
              <h2>HaGAT performance</h2>
            </div>
            <div className="section-note">
              {evaluation?.dataset ?? "Evaluation metadata unavailable"}
            </div>
          </div>

          <div className="metrics-grid">
            {comparisonRows.map(([label, key]) => (
              <MetricCard
                key={key}
                label={label}
                value={evaluation?.metrics?.[key]}
              />
            ))}
          </div>

          <div className="evidence-grid">
            <EvidenceImage
              title="ROC curve"
              file={evaluationFiles?.roc_curve}
            />
            <EvidenceImage
              title="Confusion matrix"
              file={evaluationFiles?.confusion_matrix}
            />
          </div>
        </section>

        <section id="comparison" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">06 · Model comparison</div>
              <h2>Baseline versus proposed model</h2>
            </div>
            <div className="section-note">
              Values shown exactly as returned by the comparison endpoint.
            </div>
          </div>

          <div className="panel comparison-panel">
            <div className="comparison-head">
              <div>
                <div className="panel-title">{comparison?.title ?? "Model comparison"}</div>
                <p>{comparison?.description ?? "No comparison description available."}</p>
              </div>
              <div className="comparison-legend">
                {Object.keys(comparison?.models ?? {}).map((model) => (
                  <span key={model}>{model}</span>
                ))}
              </div>
            </div>

            {Object.keys(comparison?.models ?? {}).length > 0 ? (
              <div className="comparison-table">
                <div className="comparison-row comparison-header-row">
                  <span>Metric</span>
                  {Object.keys(comparison?.models ?? {}).map((model) => (
                    <span key={model}>{model}</span>
                  ))}
                </div>

                {comparisonRows.map(([label, key]) => (
                  <div className="comparison-row" key={key}>
                    <span>{label}</span>
                    {Object.entries(comparison?.models ?? {}).map(([model, values]) => (
                      <span key={model} className="comparison-value">
                        {pct(values?.[key])}
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-inline">Comparison data unavailable.</div>
            )}
          </div>
        </section>

        <section id="history" className="section-block">
          <div className="section-heading">
            <div>
              <div className="section-kicker">07 · History</div>
              <h2>Prediction audit trail</h2>
            </div>
            {history.length > 0 && (
              <button className="secondary-button" onClick={clearHistory}>
                Clear history
              </button>
            )}
          </div>

          <div className="panel history-panel">
            {historyLoading ? (
              <div className="empty-inline">Loading authenticated history…</div>
            ) : history.length === 0 ? (
              <div className="empty-inline">
                No authenticated prediction records are available.
              </div>
            ) : (
              history.slice(0, 20).map((item) => (
                <div className="history-row" key={item.id}>
                  <div className="history-pair">
                    <strong>{shortName(item.drug_name)}</strong>
                    <span>×</span>
                    <strong>{shortName(item.microbe_name)}</strong>
                  </div>
                  <div className="history-score">
                    <span>{item.prediction >= 0.5 ? "Interaction" : "No interaction"}</span>
                    <strong>{pct(item.prediction)}</strong>
                  </div>
                  <time>{new Date(item.created_at).toLocaleString()}</time>
                </div>
              ))
            )}
          </div>
        </section>

        <footer className="research-footer">
          <div>
            <strong>DrugMicrobeAI</strong>
            <span>Research interface for drug–microbe interaction prediction.</span>
          </div>
          <span>Graph neural networks · HaGAT · Reproducible evaluation</span>
        </footer>
      </section>
    </main>
  );
}

function Stat({ label, value }: { label: string; value?: number | null }) {
  return (
    <div className="stat-card">
      <div className="stat-label">{label}</div>
      <div className="stat-value">
        {typeof value === "number" ? value.toLocaleString() : "—"}
      </div>
    </div>
  );
}

function Pipeline({ n, label }: { n: string; label: string }) {
  return (
    <div className="pipeline-item">
      <span>{n}</span>
      <strong>{label}</strong>
    </div>
  );
}

function EntitySelector({
  label,
  value,
  placeholder,
  items,
  selected,
  onChange,
  onSelect,
}: {
  label: string;
  value: string;
  placeholder: string;
  items: Item[];
  selected: Item | null;
  onChange: (value: string) => void;
  onSelect: (item: Item) => void;
}) {
  return (
    <div className="entity-selector">
      <label>{label}</label>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
      />
      {items.length > 0 && (
        <div className="entity-results">
          {items.map((item) => (
            <button
              key={item.id}
              className={selected?.id === item.id ? "selected-result" : ""}
              onClick={() => onSelect(item)}
            >
              <span>{item.id}</span>
              <strong>{item.name}</strong>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value?: number }) {
  const normalized = metric(value);
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{pct(value)}</div>
      <div className="metric-bar">
        <div style={{ width: `${normalized * 100}%` }} />
      </div>
    </div>
  );
}

function EvidenceImage({
  title,
  file,
}: {
  title: string;
  file?: { available?: boolean; url?: string };
}) {
  return (
    <div className="panel evidence-panel">
      <div className="panel-title">{title}</div>
      {file?.available && file.url ? (
        <img
          src={`${API_URL}${file.url}`}
          alt={title}
          className="evidence-image"
        />
      ) : (
        <div className="evidence-placeholder">
          <span>Not available</span>
          <small>Generate the evaluation artifact on the backend.</small>
        </div>
      )}
    </div>
  );
}
