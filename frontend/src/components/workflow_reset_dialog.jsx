import { useEffect, useRef } from "react";
import { Icon } from "./common";

// Native modal owns focus containment and Escape; fallback supports DOM-only tests.
export default function WorkflowResetDialog({ onClose, onConfirm }) {
  const dialog = useRef(null);
  useEffect(() => {
    const element = dialog.current, previous = document.activeElement;
    if (typeof element.showModal === "function") element.showModal();
    else element.setAttribute("open", "");
    element.querySelector("button")?.focus();
    return () => { element.close?.(); previous?.focus(); };
  }, []);
  return <dialog ref={dialog} className="workflow-reset-modal" role="alertdialog" aria-modal="true" aria-labelledby="clear-workflow-heading"
    onCancel={(event) => { event.preventDefault(); onClose(); }}>
    <span className="modal-icon"><Icon name="upload" size={22} /></span>
    <h3 id="clear-workflow-heading">Start a new video?</h3>
    <p>This clears the temporary draft and chat. Any current workflow request will be cancelled. Saved procedures are kept.</p>
    <div className="button-row"><button type="button" className="button secondary" onClick={onClose}>Keep current video</button>
      <button type="button" className="button primary" onClick={onConfirm}>Clear current workflow</button></div>
  </dialog>;
}
