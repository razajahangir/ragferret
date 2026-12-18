import { useCallback, useEffect, useState } from "react";
import { ApiError, api, type Collection } from "../api";
import ConfirmDialog, { type ConfirmRequest } from "../ConfirmDialog";

export default function Collections() {
  const [items, setItems] = useState<Collection[]>([]);
  const [name, setName] = useState("");
  const [fts, setFts] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<Collection | null>(null);
  const [deleting, setDeleting] = useState(false);

  const load = useCallback(async () => {
    try {
      setItems(await api<Collection[]>("/collections"));
      setError("");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      const body: { name: string; fts_language?: string } = { name: name.trim() };
      if (fts.trim()) body.fts_language = fts.trim();
      await api("/collections", { method: "POST", body: JSON.stringify(body) });
      setName("");
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function confirmDelete() {
    if (!pending) return;
    setDeleting(true);
    try {
      await api(`/collections/${encodeURIComponent(pending.name)}`, { method: "DELETE" });
      setPending(null);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  }

  const confirmRequest: ConfirmRequest | null = pending
    ? {
        title: `Delete collection “${pending.name}”?`,
        body: "All documents and chunks in this collection will be removed permanently from the local database.",
        detail: `${pending.document_count} document(s) · ${pending.chunk_count} chunk(s) · model ${pending.embedding_model}`,
        confirmText: pending.name,
        confirmLabel: "Delete collection",
        tone: "danger",
      }
    : null;

  return (
    <section className="panel glass">
      <h2>Collections</h2>
      <p className="lede">Create and manage document collections for hybrid search.</p>
      {error && <div className="error">{error}</div>}

      <form className="row" onSubmit={create} style={{ marginBottom: "1rem" }}>
        <label className="field">
          Name
          <input value={name} onChange={(e) => setName(e.target.value)} required pattern="[A-Za-z0-9][A-Za-z0-9_.-]{0,63}" />
        </label>
        <label className="field">
          FTS language
          <input value={fts} onChange={(e) => setFts(e.target.value)} placeholder="english / spanish / simple" />
        </label>
        <button className="btn" type="submit" disabled={busy}>
          Create
        </button>
      </form>

      <div className="table-scroll">
      <table className="table">
        <thead>
          <tr>
            <th>Name</th>
            <th>Model</th>
            <th>Docs</th>
            <th>Chunks</th>
            <th>FTS</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {items.map((c) => (
            <tr key={c.name}>
              <td>{c.name}</td>
              <td>
                {c.embedding_model} <span className="badge">dim {c.embedding_dim}</span>
              </td>
              <td>{c.document_count}</td>
              <td>{c.chunk_count}</td>
              <td>{c.fts_language}</td>
              <td>
                <button className="btn danger" type="button" onClick={() => setPending(c)}>
                  Delete
                </button>
              </td>
            </tr>
          ))}
          {items.length === 0 && (
            <tr>
              <td colSpan={6} className="muted">
                No collections yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      </div>

      <ConfirmDialog
        request={confirmRequest}
        busy={deleting}
        onCancel={() => !deleting && setPending(null)}
        onConfirm={() => void confirmDelete()}
      />
    </section>
  );
}
