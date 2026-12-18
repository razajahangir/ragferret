import { useCallback, useEffect, useState } from "react";
import { ApiError, api, type BenchmarkRun } from "../api";

type Baseline = {
  profile: string;
  top_k: number;
  reranker: string;
  retrieval_ok: number;
  doc_hit: number;
  passage_hit: number;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  passage_recall_at_k: number;
  passage_precision_at_k: number;
  passage_mrr: number;
  latency_ms_median: number;
  latency_ms_p95: number;
};

function pct(v: number | null | undefined) {
  if (v == null) return "—";
  return `${(100 * v).toFixed(1)}%`;
}

function rank(v: number | null | undefined) {
  if (v == null) return "—";
  return v.toFixed(3);
}

export default function Benchmarks() {
  const [baselines, setBaselines] = useState<Baseline[]>([]);
  const [runs, setRuns] = useState<BenchmarkRun[]>([]);
  const [active, setActive] = useState<BenchmarkRun | null>(null);
  const [runName, setRunName] = useState("dashboard");
  const [topK, setTopK] = useState(5);
  const [hybrid, setHybrid] = useState(true);
  const [limit, setLimit] = useState("");
  const [reuse, setReuse] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    const list = await api<BenchmarkRun[]>("/benchmarks/runs");
    setRuns(list);
    setActive((prev) => {
      const running = list.find((r) => r.status === "running" || r.status === "queued");
      if (running) return running;
      if (prev) {
        const updated = list.find((r) => r.id === prev.id);
        if (updated) return updated;
      }
      return prev;
    });
  }, []);

  useEffect(() => {
    api<Baseline[]>("/benchmarks/baselines")
      .then(setBaselines)
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
    refresh().catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, [refresh]);

  const activeId = active?.id;
  const activeStatus = active?.status;

  useEffect(() => {
    if (!activeId || (activeStatus !== "running" && activeStatus !== "queued")) return;
    const t = setInterval(() => {
      api<BenchmarkRun>(`/benchmarks/runs/${activeId}`)
        .then((job) => {
          setActive(job);
          if (job.status === "completed" || job.status === "failed") void refresh();
        })
        .catch(() => undefined);
    }, 1500);
    return () => clearInterval(t);
  }, [activeId, activeStatus, refresh]);

  async function start(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const body: Record<string, unknown> = {
        run_name: runName,
        top_k: topK,
        hybrid,
        reuse_collection: reuse,
        collection: "llm-evals",
      };
      if (limit.trim()) body.limit = Number(limit);
      const job = await api<BenchmarkRun>("/benchmarks/runs", {
        method: "POST",
        body: JSON.stringify(body),
      });
      setActive(job);
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const progressPct = active && active.total > 0 ? Math.round((100 * active.progress) / active.total) : 0;

  return (
    <section className="panel glass">
      <h2>Benchmarks</h2>
      <p className="lede">
        Run llm-evals retrieval evaluation against the current server settings. One run at a time.
        Uses the Settings lab profile (chunking, reranker, embeddings).
      </p>
      {error && <div className="error">{error}</div>}

      <h3 style={{ fontFamily: "var(--display)", marginTop: 0 }}>Shipped baselines</h3>
      <div className="table-scroll">
      <table className="table">
        <thead>
          <tr>
            <th>Profile</th>
            <th>top_k</th>
            <th>Reranker</th>
            <th>retrieval_ok</th>
            <th>doc_hit</th>
            <th>passage_hit</th>
            <th>recall@k</th>
            <th>precision@k</th>
            <th>MRR</th>
            <th>p-recall@k</th>
            <th>p-prec@k</th>
            <th>p-MRR</th>
            <th>lat med</th>
            <th>lat p95</th>
          </tr>
        </thead>
        <tbody>
          {baselines.map((b) => (
            <tr key={b.profile}>
              <td>{b.profile}</td>
              <td>{b.top_k}</td>
              <td>{b.reranker}</td>
              <td>{pct(b.retrieval_ok)}</td>
              <td>{pct(b.doc_hit)}</td>
              <td>{pct(b.passage_hit)}</td>
              <td>{rank(b.recall_at_k)}</td>
              <td>{rank(b.precision_at_k)}</td>
              <td>{rank(b.mrr)}</td>
              <td>{rank(b.passage_recall_at_k)}</td>
              <td>{rank(b.passage_precision_at_k)}</td>
              <td>{rank(b.passage_mrr)}</td>
              <td>{b.latency_ms_median} ms</td>
              <td>{b.latency_ms_p95} ms</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>

      <h3 style={{ fontFamily: "var(--display)" }}>New run</h3>
      <form className="row" onSubmit={start}>
        <label className="field">
          run_name
          <input value={runName} onChange={(e) => setRunName(e.target.value)} required pattern="[A-Za-z0-9][A-Za-z0-9_.-]{0,63}" />
        </label>
        <label className="field">
          top_k
          <input type="number" min={1} max={50} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
        </label>
        <label className="field">
          hybrid
          <select value={hybrid ? "true" : "false"} onChange={(e) => setHybrid(e.target.value === "true")}>
            <option value="true">true</option>
            <option value="false">false</option>
          </select>
        </label>
        <label className="field">
          limit (smoke)
          <input value={limit} onChange={(e) => setLimit(e.target.value)} placeholder="e.g. 10" />
        </label>
        <label className="field">
          reuse collection
          <select value={reuse ? "true" : "false"} onChange={(e) => setReuse(e.target.value === "true")}>
            <option value="false">false</option>
            <option value="true">true</option>
          </select>
        </label>
        <button className="btn" type="submit" disabled={busy}>
          Start
        </button>
      </form>

      {active && (
        <div className="glass" style={{ padding: "1rem", marginTop: "1rem" }}>
          <div className="row">
            <strong>{active.run_name}</strong>
            <span className="badge">{active.status}</span>
            <span className="muted">{active.message}</span>
          </div>
          {(active.status === "running" || active.status === "queued") && (
            <div className="progress">
              <span style={{ width: `${progressPct}%` }} />
            </div>
          )}
          <p className="muted">
            {active.progress}/{active.total || "?"}
          </p>
          {active.error && <div className="error">{active.error}</div>}
          {active.summary && (
            <table className="table">
              <tbody>
                <tr>
                  <td>retrieval_ok</td>
                  <td>{pct(active.summary.retrieval_ok_rate)}</td>
                </tr>
                <tr>
                  <td>doc_hit</td>
                  <td>{pct(active.summary.doc_hit_rate)}</td>
                </tr>
                <tr>
                  <td>passage_hit</td>
                  <td>{pct(active.summary.passage_hit_rate)}</td>
                </tr>
                <tr>
                  <td>recall@k</td>
                  <td>{rank(active.summary.recall_at_k)}</td>
                </tr>
                <tr>
                  <td>precision@k</td>
                  <td>{rank(active.summary.precision_at_k)}</td>
                </tr>
                <tr>
                  <td>MRR</td>
                  <td>{rank(active.summary.mrr)}</td>
                </tr>
                <tr>
                  <td>passage recall@k</td>
                  <td>{rank(active.summary.passage_recall_at_k)}</td>
                </tr>
                <tr>
                  <td>passage precision@k</td>
                  <td>{rank(active.summary.passage_precision_at_k)}</td>
                </tr>
                <tr>
                  <td>passage MRR</td>
                  <td>{rank(active.summary.passage_mrr)}</td>
                </tr>
                <tr>
                  <td>latency median</td>
                  <td>{active.summary.latency_ms_median ?? "—"} ms</td>
                </tr>
                <tr>
                  <td>latency p95</td>
                  <td>{active.summary.latency_ms_p95 ?? "—"} ms</td>
                </tr>
              </tbody>
            </table>
          )}
        </div>
      )}

      <h3 style={{ fontFamily: "var(--display)" }}>History</h3>
      <div className="table-scroll">
      <table className="table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Status</th>
            <th>retrieval_ok</th>
            <th>Finished</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id}>
              <td>
                <button className="btn ghost" type="button" onClick={() => setActive(r)}>
                  {r.run_name}
                </button>
              </td>
              <td>{r.status}</td>
              <td>{pct(r.summary?.retrieval_ok_rate)}</td>
              <td className="muted">{r.finished_at ?? "—"}</td>
            </tr>
          ))}
          {runs.length === 0 && (
            <tr>
              <td colSpan={4} className="muted">
                No runs yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      </div>
    </section>
  );
}
