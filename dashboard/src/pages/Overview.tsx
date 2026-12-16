import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Health } from "../api";

export default function Overview() {
  const [health, setHealth] = useState<Health | null>(null);
  const [version, setVersion] = useState<{ version: string; api: string } | null>(null);
  const [error, setError] = useState("");
  const [pingMsg, setPingMsg] = useState("");

  useEffect(() => {
    Promise.all([
      fetch("/health/ready").then(async (r) => ({ ok: r.ok, body: await r.json() })),
      fetch("/version").then((r) => r.json()),
    ])
      .then(([h, v]) => {
        setHealth(h.body as Health);
        setVersion(v);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const ready = health?.status === "ok";

  return (
    <section className="panel glass">
      <h2>Overview</h2>
      <p className="lede">Service health and quick links. Bound to 127.0.0.1 on the host.</p>
      {error && <div className="error">{error}</div>}

      <div className="grid cols-3">
        <div className="stat glass">
          <div className="label">Status</div>
          <div className={`value ${ready ? "ok" : "bad"}`}>{health?.status ?? "…"}</div>
        </div>
        <div className="stat glass">
          <div className="label">Version</div>
          <div className="value">{version ? `${version.version} (api ${version.api})` : "…"}</div>
        </div>
        <div className="stat glass">
          <div className="label">Embedding</div>
          <div className="value">{health ? `${health.provider} · ${health.model}` : "…"}</div>
        </div>
        <div className="stat glass">
          <div className="label">Database</div>
          <div className={`value ${health?.database === "ok" ? "ok" : "bad"}`}>
            {health?.database ?? "…"}
          </div>
        </div>
        <div className="stat glass">
          <div className="label">Embedder</div>
          <div className={`value ${health?.embedder === "ok" ? "ok" : "bad"}`}>
            {health?.embedder ?? "…"}
          </div>
        </div>
        <div className="stat glass">
          <div className="label">Reranker</div>
          <div className="value">
            {health ? `${health.reranker}${health.reranker_model ? ` · ${health.reranker_model}` : ""}` : "…"}
          </div>
        </div>
      </div>

      <div className="row" style={{ marginTop: "1.1rem" }}>
        <Link className="btn" to="/ui/collections">
          Collections
        </Link>
        <Link className="btn ghost" to="/ui/search">
          Search lab
        </Link>
        <Link className="btn ghost" to="/ui/settings">
          Settings
        </Link>
        <Link className="btn ghost" to="/ui/benchmarks">
          Benchmarks
        </Link>
        <button
          className="btn ghost"
          type="button"
          onClick={() => {
            setError("");
            setPingMsg("");
            api("/collections")
              .then(() => setPingMsg("API reachable and key valid."))
              .catch((e) => setError(String(e.message || e)));
          }}
        >
          Ping API
        </button>
      </div>
      {pingMsg && <div className="warn">{pingMsg}</div>}
    </section>
  );
}
