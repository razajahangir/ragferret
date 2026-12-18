import { useEffect, useId, useRef, useState } from "react";

export type ConfirmRequest = {
  title: string;
  body: string;
  /** Extra risk line (e.g. counts). */
  detail?: string;
  /** If set, user must type this exact string to enable Delete. */
  confirmText?: string;
  confirmLabel?: string;
  tone?: "danger" | "default";
};

type Props = {
  request: ConfirmRequest | null;
  busy?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
};

export default function ConfirmDialog({ request, busy, onCancel, onConfirm }: Props) {
  const titleId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [typed, setTyped] = useState("");

  useEffect(() => {
    setTyped("");
    if (!request) return;
    const t = window.setTimeout(() => {
      if (request.confirmText) inputRef.current?.focus();
    }, 30);
    return () => window.clearTimeout(t);
  }, [request]);

  useEffect(() => {
    if (!request) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape" && !busy) onCancel();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [request, busy, onCancel]);

  if (!request) return null;

  const needType = Boolean(request.confirmText);
  const canConfirm = !busy && (!needType || typed === request.confirmText);
  const tone = request.tone ?? "danger";

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={(e) => e.target === e.currentTarget && !busy && onCancel()}>
      <div
        className="modal glass"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <h3 id={titleId}>{request.title}</h3>
        <p className="modal-body">{request.body}</p>
        {request.detail && <p className="modal-detail">{request.detail}</p>}
        <p className="muted modal-note">
          This only removes data from this machine&apos;s RAGFerret database. It does not change git or the
          project repo.
        </p>

        {needType && (
          <label className="field" style={{ marginTop: "0.85rem" }}>
            Type <strong>{request.confirmText}</strong> to confirm
            <input
              ref={inputRef}
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              disabled={busy}
            />
          </label>
        )}

        <div className="row" style={{ marginTop: "1.1rem", justifyContent: "flex-end" }}>
          <button className="btn ghost" type="button" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button
            className={`btn ${tone === "danger" ? "danger" : ""}`}
            type="button"
            disabled={!canConfirm}
            onClick={onConfirm}
          >
            {busy ? "Deleting…" : (request.confirmLabel ?? "Delete")}
          </button>
        </div>
      </div>
    </div>
  );
}
