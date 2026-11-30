import { useEffect, useRef, useState } from "react";
import { countProcedures } from "../api/procedures";
import { ErrorMessage, Icon } from "./common";

export default function ProcedureDeleteDialog({ target, busy, error, onClose, onConfirm }) {
  const all = target === "all", dialog = useRef(null);
  const [phrase, setPhrase] = useState("");
  const [count, setCount] = useState(null);
  const [checkingCount, setCheckingCount] = useState(all);
  useEffect(() => {
    const element = dialog.current, previous = document.activeElement;
    if (typeof element.showModal === "function") element.showModal();
    else element.setAttribute("open", "");
    element.querySelector("button")?.focus();
    return () => { element.close?.(); previous?.focus(); };
  }, []);
  useEffect(() => {
    if (!all) return;
    const controller = new AbortController();
    countProcedures(controller.signal).then((result) => {
      if (!controller.signal.aborted && Number.isSafeInteger(result?.count) && result.count >= 0) setCount(result.count);
    }).catch(() => { /* Confirmation names the full scope even if the count is unavailable. */ })
      .finally(() => { if (!controller.signal.aborted) setCheckingCount(false); });
    return () => controller.abort();
  }, [all]);
  const title = all ? "Delete all saved procedures?" : "Delete procedure?";
  return <dialog className="workflow-reset-modal procedure-delete-modal" role="alertdialog" aria-modal="true"
    aria-labelledby="procedure-delete-heading" ref={dialog}
    onCancel={(event) => { event.preventDefault(); if (!busy) onClose(); }}>
    <span className="modal-icon" aria-hidden="true"><Icon name="trash" size={20} /></span>
    <h3 id="procedure-delete-heading">{title}</h3>
    {all ? <>
      <p>This permanently removes {count === null ? "all" : `all ${count}`} saved Draft and Reviewed procedures across the entire library, including other pages and filtered results.</p>
      <label>Type <strong>DELETE ALL</strong> to confirm
        <input autoComplete="off" value={phrase} onChange={(event) => setPhrase(event.target.value)} disabled={busy} />
      </label>
    </> : <p>Permanently delete “{target.title}” and its associated saved records?</p>}
    <p>Uploaded videos, company templates, and processing jobs are kept.</p>
    {error && <ErrorMessage>{error}</ErrorMessage>}
    {busy && <p role="status">Deleting saved procedures…</p>}
    <div className="button-row">
      <button type="button" className="button secondary" disabled={busy} onClick={onClose}>Cancel</button>
      <button type="button" className="button danger" disabled={busy || (all && (checkingCount || phrase !== "DELETE ALL" || count === 0))}
        onClick={() => onConfirm(phrase, count)}>{all ? "Delete All" : "Delete procedure"}</button>
    </div>
  </dialog>;
}
