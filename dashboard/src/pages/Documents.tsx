import { useCallback, useEffect, useState } from "react";
import { ApiError, api, type Collection, type Document } from "../api";
import ConfirmDialog, { type ConfirmRequest } from "../ConfirmDialog";

export default function Documents() {
  const [collections, setCollections] = useState<Collection[]>([]);
  const [collection, setCollection] = useState("");
  const [docs, setDocs] = useState<Document[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploadInfo, setUploadInfo] = useState("");
  const [pending, setPending] = useState<Document | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadCollections = useCallback(async () => {
    const list = await api<Collection[]>("/collections");
    setCollections(list);
    if (!collection && list[0]) setCollection(list[0].name);
  }, [collection]);

  const loadDocs = useCallback(async (name: string) => {
    if (!name) {
      setDocs([]);
      return;
    }
    setDocs(await api<Document[]>(`/collections/${encodeURIComponent(name)}/documents`));
  }, []);

  useEffect(() => {
    loadCollections().catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, [loadCollections]);

  useEffect(() => {
    loadDocs(collection).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, [collection, loadDocs]);

  async function upload(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files?.length || !collection) return;
    setBusy(true);
    setError("");
    setUploadInfo("");
    try {
      const fd = new FormData();
      for (const f of files) fd.append("files", f);
      const res = await api<{
        results: Array<{
          filename: string;
          status: string;
          chunk_count?: number;
          error?: string;
          timings_ms?: Record<string, number>;
        }>;
      }>(`/collections/${encodeURIComponent(collection)}/documents`, { method: "POST", body: fd });
      setUploadInfo(
        res.results
          .map((r) =>
            r.status === "error"
              ? `${r.filename}: error — ${r.error}`
              : `${r.filename}: ${r.status} (${r.chunk_count ?? 0} chunks)`,
          )
          .join("\n"),
      );
      await loadDocs(collection);
      await loadCollections();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  }

  async function confirmDelete() {
    if (!pending) return;
    setDeleting(true);
    try {
      await api(`/collections/${encodeURIComponent(collection)}/documents/${pending.id}`, {
        method: "DELETE",
      });
      setPending(null);
      await loadDocs(collection);
      await loadCollections();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  }

  const confirmRequest: ConfirmRequest | null = pending
    ? {
        title: `Delete “${pending.filename}”?`,
        body: "This document and its chunks will be removed from the collection. You can upload the file again later if you still have it on disk.",
        detail: `${pending.chunk_count} chunk(s) · ${(pending.size_bytes / 1024).toFixed(1)} KB · collection ${collection}`,
        confirmLabel: "Delete document",
        tone: "danger",
      }
    : null;

  return (
    <section className="panel glass">
      <h2>Documents</h2>
      <p className="lede">Upload PDF, Word, Markdown, or text into a collection.</p>
      {error && <div className="error">{error}</div>}

      <div className="row" style={{ marginBottom: "1rem" }}>
        <label className="field">
          Collection
          <select value={collection} onChange={(e) => setCollection(e.target.value)}>
            {collections.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.document_count} docs)
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Upload files
          <input
            type="file"
            multiple
            accept=".pdf,.docx,.md,.txt,text/*,application/pdf"
            onChange={upload}
            disabled={!collection || busy}
          />
        </label>
      </div>

      {uploadInfo && (
        <pre className="glass" style={{ padding: "0.85rem", whiteSpace: "pre-wrap", fontSize: "0.85rem" }}>
          {uploadInfo}
        </pre>
      )}

      <div className="table-scroll">
      <table className="table">
        <thead>
          <tr>
            <th>Filename</th>
            <th>Title</th>
            <th>Chunks</th>
            <th>Size</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {docs.map((d) => (
            <tr key={d.id}>
              <td>{d.filename}</td>
              <td>{d.title ?? "—"}</td>
              <td>{d.chunk_count}</td>
              <td>{(d.size_bytes / 1024).toFixed(1)} KB</td>
              <td>
                <button className="btn danger" type="button" onClick={() => setPending(d)}>
                  Delete
                </button>
              </td>
            </tr>
          ))}
          {docs.length === 0 && (
            <tr>
              <td colSpan={5} className="muted">
                {collection ? "No documents in this collection." : "Create a collection first."}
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
