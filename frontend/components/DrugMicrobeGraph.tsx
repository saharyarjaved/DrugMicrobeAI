"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL ||
  "https://drugmicrobeai.onrender.com";

type GraphNode = {
  id: string;
  type: "drug" | "microbe";
  name: string;
  x?: number;
  y?: number;
};

type GraphLink = {
  source: string | GraphNode;
  target: string | GraphNode;
};

type GraphData = {
  nodes: GraphNode[];
  links: GraphLink[];
  statistics?: {
    drug_nodes?: number;
    microbe_nodes?: number;
    total_nodes?: number;
    interactions?: number;
  };
};

const nodeId = (v: string | GraphNode) =>
  typeof v === "string" ? v : v.id;

export default function DrugMicrobeGraph({
  selectedDrugId,
  selectedMicrobeId,
}: {
  selectedDrugId?: number;
  selectedMicrobeId?: number;
}) {
  const graphRef = useRef<any>(null);
  const [data, setData] = useState<GraphData>({ nodes: [], links: [] });
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_URL}/graph`)
      .then(async (r) => {
        if (!r.ok) throw new Error(`Graph API returned ${r.status}`);
        return r.json();
      })
      .then((json) =>
        setData({
          nodes: Array.isArray(json.nodes) ? json.nodes : [],
          links: Array.isArray(json.links)
            ? json.links
            : Array.isArray(json.edges)
              ? json.edges
              : [],
          statistics: json.statistics ?? json.stats,
        })
      )
      .catch((e) => setError(e instanceof Error ? e.message : "Graph unavailable."))
      .finally(() => setLoading(false));
  }, []);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    return data.nodes
      .filter((n) => n.name.toLowerCase().includes(q))
      .slice(0, 8);
  }, [data.nodes, query]);

  const focus = (node: GraphNode) => {
    setSelected(node);
    setQuery(node.name);
    setTimeout(() => {
      if (
        graphRef.current &&
        typeof node.x === "number" &&
        typeof node.y === "number"
      ) {
        graphRef.current.centerAt(node.x, node.y, 500);
        graphRef.current.zoom(4, 500);
      }
    }, 80);
  };

  const highlighted = useMemo(() => {
    const ids = new Set<string>();

    if (
      typeof selectedDrugId === "number" &&
      typeof selectedMicrobeId === "number"
    ) {
      ids.add(`drug_${selectedDrugId}`);
      ids.add(`microbe_${selectedMicrobeId}`);
    }

    if (selected) {
      ids.add(selected.id);
      data.links.forEach((link) => {
        const s = nodeId(link.source);
        const t = nodeId(link.target);
        if (s === selected.id) ids.add(t);
        if (t === selected.id) ids.add(s);
      });
    }

    return ids;
  }, [data.links, selected, selectedDrugId, selectedMicrobeId]);

  const highlightedLinks = useMemo(() => {
    const set = new Set<number>();

    data.links.forEach((link, i) => {
      const s = nodeId(link.source);
      const t = nodeId(link.target);

      if (selected && (s === selected.id || t === selected.id)) set.add(i);

      if (
        typeof selectedDrugId === "number" &&
        typeof selectedMicrobeId === "number" &&
        ((s === `drug_${selectedDrugId}` &&
          t === `microbe_${selectedMicrobeId}`) ||
          (t === `drug_${selectedDrugId}` &&
            s === `microbe_${selectedMicrobeId}`))
      ) {
        set.add(i);
      }
    });

    return set;
  }, [data.links, selected, selectedDrugId, selectedMicrobeId]);

  if (loading) {
    return (
      <div className="network-frame network-loading">
        <div className="network-loading-title">Loading heterogeneous network</div>
        <div className="network-loading-line" />
        <div className="network-loading-line short" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="network-frame network-error">
        <strong>Network unavailable</strong>
        <span>{error}</span>
      </div>
    );
  }

  return (
    <div className="network-frame">
      <div className="network-toolbar">
        <div>
          <span className="network-kicker">Bipartite graph</span>
          <span className="network-count">
            {data.statistics?.total_nodes ?? data.nodes.length} nodes ·{" "}
            {data.statistics?.interactions ?? data.links.length} interactions
          </span>
        </div>

        <div className="network-search">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search network entities…"
          />
          {matches.length > 0 && (
            <div className="network-search-results">
              {matches.map((n) => (
                <button key={n.id} onClick={() => focus(n)}>
                  <span className={n.type === "drug" ? "node-dot drug" : "node-dot microbe"} />
                  <strong>{n.name}</strong>
                  <small>{n.type}</small>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="network-canvas">
        <ForceGraph2D
          ref={graphRef}
          graphData={data}
          backgroundColor="#071016"
          linkColor={(link: any, i: number) =>
            highlightedLinks.has(i)
              ? "rgba(240,190,92,0.85)"
              : "rgba(148,163,184,0.12)"
          }
          linkWidth={(link: any, i: number) =>
            highlightedLinks.has(i) ? 2.2 : 0.45
          }
          linkDirectionalParticles={(link: any, i: number) =>
            highlightedLinks.has(i) ? 2 : 0
          }
          linkDirectionalParticleWidth={2}
          nodeRelSize={4}
          nodeCanvasObject={(
            node: any,
            ctx: CanvasRenderingContext2D,
            scale: number
          ) => {
            const isDrug = node.type === "drug";
            const active = highlighted.has(node.id);
            const radius = active ? 6 : isDrug ? 3.4 : 4.2;

            ctx.beginPath();
            ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
            ctx.fillStyle = active
              ? "#f0be5c"
              : isDrug
                ? "#66d9e8"
                : "#8dd3a7";
            ctx.fill();

            if (active) {
              ctx.beginPath();
              ctx.arc(node.x, node.y, radius + 3, 0, Math.PI * 2);
              ctx.strokeStyle = "rgba(240,190,92,0.28)";
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }

            if (scale >= 2.2 || active) {
              const label = String(node.name);
              ctx.font = `${Math.max(8, 10 / scale)}px Arial`;
              ctx.textAlign = "center";
              ctx.textBaseline = "top";
              ctx.fillStyle = active ? "#fff4d0" : "#a9bac3";
              ctx.fillText(
                label.length > 34 ? `${label.slice(0, 34)}…` : label,
                node.x,
                node.y + radius + 4
              );
            }
          }}
          onNodeClick={(node: any) => focus(node)}
          cooldownTicks={120}
          d3AlphaDecay={0.035}
          d3VelocityDecay={0.35}
          enableNodeDrag
        />

        <div className="network-legend">
          <span><i className="legend-dot drug" /> Drug</span>
          <span><i className="legend-dot microbe" /> Microorganism</span>
          <span><i className="legend-dot selected" /> Selected / neighbourhood</span>
        </div>
      </div>

      <div className="network-footer">
        <span>
          {data.statistics?.drug_nodes ?? data.nodes.filter((n) => n.type === "drug").length} drugs
        </span>
        <span>
          {data.statistics?.microbe_nodes ?? data.nodes.filter((n) => n.type === "microbe").length} microorganisms
        </span>
        <span>Node click → local neighbourhood</span>
      </div>
    </div>
  );
}
