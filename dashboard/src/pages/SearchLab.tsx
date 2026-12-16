import { useEffect, useState } from "react";
import { ApiError, api, type Collection, type SearchResponse } from "../api";

export default function SearchLab() {
  const [collections, setCollections] = useState<Collection[]>([]);
  const [collection, setCollection] = useState("");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [hybrid, setHybrid] = useState(true);
  const [rerank, setRerank] = useState<"" | "on" | "off">("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api<Collection[]>("/collections")
      .then((list) => {
        setCollections(list);
        if (list[0]) setCollection(list[0].name);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  async function run(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const body: Record<string, unknown> = {
        query,
        collection,
        top_k: topK,
        hybrid,
      };
      if (rerank === "on") body.rerank = true;
      if (rerank === "off") body.rerank = false;
      setResult(await api<SearchResponse>("/search", { method: "POST", body: JSON.stringify(body) }));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
      setResult(null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel glass">
      <h2>Search lab</h2>
      <p className="lede">Try hybrid or vector search, tune top_k, and optionally override the reranker.</p>
      {error && <div className="error">{error}</div>}

      <form onSubmit={run}>
        <div className="row">
          <label className="field" style={{ flex: 2 }}>
            Query
            <input value={query} onChange={(e) => setQuery(e.target.value)} required maxLength={2000} />
          </label>
        </div>
        <div className="row" style={{ marginTop: "0.65rem" }}>
          <label className="field">
            Collection
            <select value={collection} onChange={(e) => setCollection(e.target.value)} required>
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            top_k
            <input type="number" min={1} max={50} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
          </label>
          <label className="field">
            Mode
            <select value={hybrid ? "hybrid" : "vector"} onChange={(e) => setHybrid(e.target.value === "hybrid")}>
              <option value="hybrid">Hybrid (vector + keyword)</option>
              <option value="vector">Vector only</option>
            </select>
          </label>
          <label className="field">
            Rerank
            <select value={rerank} onChange={(e) => setRerank(e.target.value as "" | "on" | "off")}>
              <option value="">Server default</option>
              <option value="on">Force on</option>
              <option value="off">Force off</option>
            </select>
          </label>
          <button className="btn" type="submit" disabled={busy || !collection}>
            Search
          </button>
        </div>
      </form>

      {result && (
        <div style={{ marginTop: "1.1rem" }}>
          <div className="row" style={{ marginBottom: "0.75rem" }}>
            <span className="badge">mode {result.mode}</span>
            {Object.entries(result.timings_ms).map(([k, v]) =>
              v == null ? null : (
                <span className="badge" key={k}>
                  {k}: {v} ms
                </span>
              ),
            )}
          </div>
          {result.hits.map((h) => (
            <article className="hit glass" key={`${h.document_id}-${h.chunk_id}`}>
              <div className="meta">
                <strong>{h.filename}</strong>
                <span>{h.section ?? "—"}</span>
                <span>score {h.score.toFixed(4)}</span>
                <span>
                  ranks{" "}
                  {Object.entries(h.ranks)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(", ")}
                </span>
              </div>
              <div className="text">{h.text}</div>
            </article>
          ))}
          {result.hits.length === 0 && <p className="muted">No hits.</p>}
        </div>
      )}
    </section>
  );
}
