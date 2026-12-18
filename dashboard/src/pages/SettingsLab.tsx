import { useEffect, useState } from "react";
import { ApiError, api, type SettingsOut } from "../api";

const NUMBER_FIELDS = new Set([
  "embedding_dim",
  "embedding_timeout_s",
  "embed_max_tokens",
  "embed_batch_size",
  "embed_threads",
  "chunk_tokens",
  "chunk_overlap_ratio",
  "candidates_k",
  "rrf_k",
  "default_top_k",
  "max_top_k",
  "dedup_overlap_ratio",
  "rerank_candidates",
  "rerank_min_score",
  "rerank_min_keep",
  "rerank_max_tokens",
  "rerank_threads",
  "max_upload_mb",
  "db_pool_min",
  "db_pool_max",
]);

const BOOL_FIELDS = new Set(["allow_download", "hybrid_enabled", "dedup_near_chunks"]);
const SKIP_PATCH_KEYS = new Set(["embedding_api_key_set", "database_url_set", "database"]);

type DbSummary = {
  host?: string;
  port?: number;
  user?: string;
  database?: string;
  password_set?: boolean;
};

export default function SettingsLab() {
  const [data, setData] = useState<SettingsOut | null>(null);
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [embeddingApiKey, setEmbeddingApiKey] = useState("");
  const [clearEmbeddingApiKey, setClearEmbeddingApiKey] = useState(false);
  const [dbHost, setDbHost] = useState("");
  const [dbPort, setDbPort] = useState("5432");
  const [dbUser, setDbUser] = useState("");
  const [dbName, setDbName] = useState("");
  const [dbPassword, setDbPassword] = useState("");
  const [error, setError] = useState("");
  const [ok, setOk] = useState("");
  const [busy, setBusy] = useState(false);

  function applyDbFromSettings(s: SettingsOut) {
    const db = (s.tunable.database || {}) as DbSummary;
    setDbHost(String(db.host ?? ""));
    setDbPort(String(db.port ?? 5432));
    setDbUser(String(db.user ?? ""));
    setDbName(String(db.database ?? ""));
    setDbPassword("");
  }

  async function load() {
    const s = await api<SettingsOut>("/settings");
    setData(s);
    setDraft({ ...s.tunable });
    setEmbeddingApiKey("");
    setClearEmbeddingApiKey(false);
    applyDbFromSettings(s);
  }

  useEffect(() => {
    load().catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  function setField(key: string, raw: string) {
    let value: unknown = raw;
    if (BOOL_FIELDS.has(key)) value = raw === "true";
    else if (NUMBER_FIELDS.has(key)) value = raw === "" ? null : Number(raw);
    setDraft((d) => ({ ...d, [key]: value }));
  }

  function applyPreset(id: string) {
    const preset = data?.presets.find((p) => p.id === id);
    if (!preset) return;
    const next = { ...draft };
    for (const [k, v] of Object.entries(preset)) {
      if (k === "id" || k === "label") continue;
      next[k] = v;
    }
    setDraft(next);
  }

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (!data) return;
    setBusy(true);
    setError("");
    setOk("");
    const patch: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(draft)) {
      if (SKIP_PATCH_KEYS.has(k)) continue;
      if (JSON.stringify(v) !== JSON.stringify(data.tunable[k])) patch[k] = v;
    }
    if (clearEmbeddingApiKey) {
      patch.clear_embedding_api_key = true;
    } else if (embeddingApiKey.trim()) {
      patch.embedding_api_key = embeddingApiKey.trim();
    }

    const prev = (data.tunable.database || {}) as DbSummary;
    const dbChanged =
      dbHost !== String(prev.host ?? "") ||
      dbPort !== String(prev.port ?? 5432) ||
      dbUser !== String(prev.user ?? "") ||
      dbName !== String(prev.database ?? "") ||
      Boolean(dbPassword.trim());
    if (dbChanged) {
      patch.database_host = dbHost.trim();
      patch.database_port = Number(dbPort) || 5432;
      patch.database_user = dbUser.trim();
      patch.database_name = dbName.trim();
      if (dbPassword.trim()) patch.database_password = dbPassword.trim();
    }

    try {
      const s = await api<SettingsOut>("/settings", { method: "PATCH", body: JSON.stringify(patch) });
      setData(s);
      setDraft({ ...s.tunable });
      setEmbeddingApiKey("");
      setClearEmbeddingApiKey(false);
      applyDbFromSettings(s);
      setOk("Settings applied (models / Postgres reloaded in-process where needed).");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  if (!data) {
    return (
      <section className="panel glass">
        <h2>Settings lab</h2>
        {error ? <div className="error">{error}</div> : <p className="muted">Loading…</p>}
      </section>
    );
  }

  const t = draft;

  return (
    <section className="panel glass">
      <h2>Settings lab</h2>
      <p className="lede">
        Tune chunking, search, reranker, and embedding presets. Apply reloads components in-process.
        Saved chunk strategy: <strong>{data.chunk_strategy}</strong>. A new strategy, chunk size, or overlap
        applies the next time a file is stored. Uploading the same bytes again is a duplicate and keeps
        the old chunks. Upload new bytes, or delete the file and upload it again, to rechunk.
        Changing the embedding model requires collections that match the new model id / dim (or create a fresh collection).
      </p>
      {error && <div className="error">{error}</div>}
      {ok && <div className="warn">{ok}</div>}

      <div className="row" style={{ marginBottom: "1rem" }}>
        <label className="field">
          Embedding preset
          <select defaultValue="" onChange={(e) => e.target.value && applyPreset(e.target.value)}>
            <option value="">Choose a preset…</option>
            {data.presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      <form onSubmit={save}>
        <h3 style={{ fontFamily: "var(--display)", marginTop: 0 }}>Chunking</h3>
        <div className="row">
          <label className="field">
            chunk_strategy
            <select value={String(t.chunk_strategy ?? "sentence_packer")} onChange={(e) => setField("chunk_strategy", e.target.value)}>
              <option value="sentence_packer">sentence_packer</option>
              <option value="paragraph_packer">paragraph_packer</option>
              <option value="recursive">recursive</option>
              <option value="hierarchical">hierarchical</option>
            </select>
          </label>
          <label className="field">
            chunk_tokens
            <input type="number" value={String(t.chunk_tokens ?? "")} onChange={(e) => setField("chunk_tokens", e.target.value)} />
          </label>
          <label className="field">
            chunk_overlap_ratio
            <input type="number" step="0.05" value={String(t.chunk_overlap_ratio ?? "")} onChange={(e) => setField("chunk_overlap_ratio", e.target.value)} />
          </label>
          <label className="field">
            token_counter
            <select value={String(t.token_counter ?? "approx")} onChange={(e) => setField("token_counter", e.target.value)}>
              <option value="approx">approx</option>
              <option value="model">model</option>
            </select>
          </label>
        </div>

        <h3 style={{ fontFamily: "var(--display)" }}>Search defaults</h3>
        <div className="row">
          <label className="field">
            hybrid_enabled
            <select value={String(t.hybrid_enabled)} onChange={(e) => setField("hybrid_enabled", e.target.value)}>
              <option value="true">true</option>
              <option value="false">false</option>
            </select>
          </label>
          <label className="field">
            candidates_k
            <input type="number" value={String(t.candidates_k ?? "")} onChange={(e) => setField("candidates_k", e.target.value)} />
          </label>
          <label className="field">
            rrf_k
            <input type="number" value={String(t.rrf_k ?? "")} onChange={(e) => setField("rrf_k", e.target.value)} />
          </label>
          <label className="field">
            default_top_k
            <input type="number" value={String(t.default_top_k ?? "")} onChange={(e) => setField("default_top_k", e.target.value)} />
          </label>
          <label className="field">
            dedup_near_chunks
            <select value={String(t.dedup_near_chunks)} onChange={(e) => setField("dedup_near_chunks", e.target.value)}>
              <option value="true">true</option>
              <option value="false">false</option>
            </select>
          </label>
          <label className="field">
            dedup_overlap_ratio
            <input type="number" step="0.05" value={String(t.dedup_overlap_ratio ?? "")} onChange={(e) => setField("dedup_overlap_ratio", e.target.value)} />
          </label>
        </div>

        <h3 style={{ fontFamily: "var(--display)" }}>Reranker</h3>
        <div className="row">
          <label className="field">
            reranker
            <select value={String(t.reranker ?? "none")} onChange={(e) => setField("reranker", e.target.value)}>
              <option value="none">none</option>
              <option value="local">local</option>
            </select>
          </label>
          <label className="field">
            rerank_candidates
            <input type="number" value={String(t.rerank_candidates ?? "")} onChange={(e) => setField("rerank_candidates", e.target.value)} />
          </label>
          <label className="field">
            rerank_min_score
            <input type="number" step="0.05" value={String(t.rerank_min_score ?? "")} onChange={(e) => setField("rerank_min_score", e.target.value)} />
          </label>
          <label className="field">
            rerank_min_keep
            <input type="number" value={String(t.rerank_min_keep ?? "")} onChange={(e) => setField("rerank_min_keep", e.target.value)} />
          </label>
        </div>

        <h3 style={{ fontFamily: "var(--display)" }}>Embeddings</h3>
        <div className="warn">
          Switching models reloads the embedder. Existing collections keep their stored model id — mismatched
          uploads/searches return 409 until you use a matching collection. The remote embedding API key is
          stored under the models volume (not echoed back); RAGFerret&apos;s own login key stays in{" "}
          <code>.env</code>.
        </div>
        <div className="row">
          <label className="field">
            embedding_provider
            <select value={String(t.embedding_provider ?? "local")} onChange={(e) => setField("embedding_provider", e.target.value)}>
              <option value="local">local</option>
              <option value="api">api</option>
            </select>
          </label>
          <label className="field">
            embedding_model
            <input value={String(t.embedding_model ?? "")} onChange={(e) => setField("embedding_model", e.target.value)} />
          </label>
          <label className="field">
            embedding_dim
            <input type="number" value={String(t.embedding_dim ?? "")} onChange={(e) => setField("embedding_dim", e.target.value)} />
          </label>
          <label className="field">
            embedding_base_url
            <input value={String(t.embedding_base_url ?? "")} onChange={(e) => setField("embedding_base_url", e.target.value)} placeholder="https://…/v1" />
          </label>
          <label className="field" style={{ flex: 1.4 }}>
            embedding_api_key{" "}
            <span className="badge">{t.embedding_api_key_set ? "set" : "not set"}</span>
            <input
              type="password"
              autoComplete="off"
              value={embeddingApiKey}
              disabled={clearEmbeddingApiKey}
              onChange={(e) => {
                setEmbeddingApiKey(e.target.value);
                if (e.target.value) setClearEmbeddingApiKey(false);
              }}
              placeholder={t.embedding_api_key_set ? "leave blank to keep current key" : "sk-… or provider token"}
            />
          </label>
          <label className="field" style={{ flex: "0 0 auto", minWidth: "140px" }}>
            clear key
            <select
              value={clearEmbeddingApiKey ? "true" : "false"}
              onChange={(e) => {
                const on = e.target.value === "true";
                setClearEmbeddingApiKey(on);
                if (on) setEmbeddingApiKey("");
              }}
            >
              <option value="false">keep</option>
              <option value="true">clear on apply</option>
            </select>
          </label>
          <label className="field">
            local_model_repo
            <input value={String(t.local_model_repo ?? "")} onChange={(e) => setField("local_model_repo", e.target.value)} />
          </label>
          <label className="field">
            local_model_file
            <input value={String(t.local_model_file ?? "")} onChange={(e) => setField("local_model_file", e.target.value)} />
          </label>
        </div>

        <h3 style={{ fontFamily: "var(--display)" }}>PostgreSQL</h3>
        <div className="warn">
          Apply reconnects the pool and bootstraps schema on the target. Compose default host is{" "}
          <code>db</code> (the bundled container). For a host Postgres from Docker use{" "}
          <code>host.docker.internal</code> (or the host IP). Password is never shown — leave blank to keep
          the current one when only host/user/db change.
        </div>
        <div className="row">
          <label className="field">
            host
            <input value={dbHost} onChange={(e) => setDbHost(e.target.value)} placeholder="db" />
          </label>
          <label className="field" style={{ flex: "0 0 110px", minWidth: "110px" }}>
            port
            <input value={dbPort} onChange={(e) => setDbPort(e.target.value)} inputMode="numeric" />
          </label>
          <label className="field">
            user
            <input value={dbUser} onChange={(e) => setDbUser(e.target.value)} placeholder="rag" />
          </label>
          <label className="field">
            database
            <input value={dbName} onChange={(e) => setDbName(e.target.value)} placeholder="rag" />
          </label>
          <label className="field" style={{ flex: 1.3 }}>
            password{" "}
            <span className="badge">
              {(t.database as DbSummary | undefined)?.password_set ? "set" : "not set"}
            </span>
            <input
              type="password"
              autoComplete="new-password"
              value={dbPassword}
              onChange={(e) => setDbPassword(e.target.value)}
              placeholder={
                (t.database as DbSummary | undefined)?.password_set
                  ? "leave blank to keep current"
                  : "required for a new target"
              }
            />
          </label>
          <label className="field" style={{ flex: "0 0 120px", minWidth: "120px" }}>
            pool min
            <input
              type="number"
              value={String(t.db_pool_min ?? "")}
              onChange={(e) => setField("db_pool_min", e.target.value)}
            />
          </label>
          <label className="field" style={{ flex: "0 0 120px", minWidth: "120px" }}>
            pool max
            <input
              type="number"
              value={String(t.db_pool_max ?? "")}
              onChange={(e) => setField("db_pool_max", e.target.value)}
            />
          </label>
        </div>

        <div className="row" style={{ marginTop: "1rem" }}>
          <button className="btn" type="submit" disabled={busy}>
            Apply settings
          </button>
        </div>
      </form>

      <h3 style={{ fontFamily: "var(--display)" }}>Read-only</h3>
      <table className="table">
        <tbody>
          {Object.entries(data.readonly).map(([k, v]) => (
            <tr key={k}>
              <td>{k}</td>
              <td>
                <code>{String(v)}</code>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
