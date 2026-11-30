import { useEffect, useRef } from "react";
import { Link, useLocation } from "react-router-dom";
import AutomatedDraftPreview from "../components/automated_draft_preview";
import DraftExportOptions from "../components/draft_export_options";
import { EmptyState, ErrorMessage, Icon, LoadingState } from "../components/common";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import { draftTime } from "../utils/draft_time";
import { GenerationProgress } from "../components/ai_workflow_status";
import DraftSaveStatus from "../components/draft_save_status";

export default function ProcedurePreview() {
  const { video, draft, selectedStep, setSelectedStep, busy, status, statusError, checkStatus, restoredNote, persistenceError, generationProgress, savedDraft, retrySave, workflowDisabled } = useAutomatedWorkflow();
  const location = useLocation(), exportSection = useRef(null);
  const hasDraft = !!video && draft?.steps?.length > 0;
  useEffect(() => { if (hasDraft && status == null && !statusError && !busy) checkStatus(); }, []);
  useEffect(() => {
    const match = /^#draft-step-(\d+)$/.exec(location.hash);
    if (!hasDraft || busy === "generate" || !match) return;
    const step = Number(match[1]);
    if (!draft.steps.some((row) => row.step === step)) return;
    if (selectedStep !== step) setSelectedStep(step);
    const element = document.getElementById(`draft-step-${step}`);
    element?.focus({ preventScroll: true }); element?.scrollIntoView?.({ block: "center" });
  }, [location.hash, draft, busy]);
  function goToExport() {
    const element = exportSection.current;
    element?.focus({ preventScroll: true });
    element?.scrollIntoView?.({ block: "start", behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }
  if (busy === "generate") return <div className="procedure-preview-page">
    <h1>Procedure generation in progress</h1><GenerationProgress progress={generationProgress} />
    <Link className="text-link" to="/?workflow=preview">Go to Upload</Link>
  </div>;
  if (!hasDraft) return <div className="procedure-preview-page">
    <EmptyState title="No generated procedure yet">
      Upload and process a video first to create a procedure draft.<br />
      <Link className="button primary" to="/?workflow=preview">Go to Upload</Link>
    </EmptyState>
  </div>;
  return <div className="procedure-preview-page">
    <Link className="text-link preview-back" to="/?workflow=preview"><Icon name="arrow" size={16} className="point-back" />Back to Upload</Link>
    <div className="page-intro figma-page-header"><div>
      <span className="eyebrow">Generated procedure <span className="badge">Read-only preview</span></span><h1>Generated Procedure</h1>
      <p>Review the AI-generated bilingual draft before exporting.</p>
    </div>
    <div className="preview-actions header-actions" aria-label="Draft actions">
      <Link className="button secondary" to="/assistant?context=draft"><Icon name="chat" size={16} />Open in AI Assistant <Icon name="arrow" size={16} /></Link>
      <button type="button" className="button secondary" aria-controls="preview-export" onClick={goToExport}><Icon name="download" size={16} />Export procedure</button>
      {savedDraft?.status === "saved" && <Link className="button primary" to={`/procedures/${savedDraft.procedureId}`}>Open saved procedure <Icon name="external" size={16} /></Link>}
    </div></div>
    <div className="draft-overview"><span className="tinted-icon blue"><Icon name="video" size={22} /></span><div className="draft-file"><h3>{video.filename}</h3><p>{draftTime(video.duration)} · {draft.steps.length} {draft.steps.length === 1 ? "step" : "steps"} · Current session</p></div><div className="badge-row"><span className="badge badge-blue">Draft</span><span className="badge">{savedDraft?.status === "saved" ? "Saved · Draft" : "Not saved"}</span><span className="badge badge-amber">Human review required</span></div></div>
    {restoredNote && <p className="workflow-restoration-note" role="status">{restoredNote}</p>}
    {persistenceError && <p className="workflow-restoration-note" role="status">{persistenceError}</p>}
    <DraftSaveStatus savedDraft={savedDraft} retrySave={retrySave} disabled={workflowDisabled} showLink={false} />
    <AutomatedDraftPreview draft={draft} selectedStep={selectedStep} videoId={video.id} />
    <div id="preview-export" className="preview-export-anchor" tabIndex={-1} ref={exportSection}>
      {statusError && <ErrorMessage onRetry={busy ? undefined : checkStatus}>{statusError}</ErrorMessage>}
      {status == null && !statusError && <LoadingState label="Checking export service…" />}
      {status?.enabled === false && <p className="quiet-note">New exports are disabled in the backend. Completed files remain available to download.</p>}
      <DraftExportOptions />
    </div>
  </div>;
}
