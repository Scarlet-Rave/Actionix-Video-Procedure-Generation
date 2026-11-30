import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import VideoUploader from "../components/video_uploader";
import { ErrorMessage, Icon } from "../components/common";
import { GenerationProgress } from "../components/ai_workflow_status";
import CompactProgress from "../components/compact_progress";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import WorkflowResetDialog from "../components/workflow_reset_dialog";
import DraftSaveStatus from "../components/draft_save_status";

export default function AutomatedUploadDashboard() {
  const workflow = useAutomatedWorkflow();
  const { file, video, draft, busy, status, statusError, uploadError, generationError,
    assistantBusy, workflowDisabled, setFile, checkStatus, upload, generate,
    restoredNote, persistenceError, clearWorkflow, generationProgress, savedDraft, retrySave } = workflow;
  const [confirmClear, setConfirmClear] = useState(false);
  const navigate = useNavigate();
  useEffect(() => { if (status == null && !statusError && !busy) checkStatus(); }, []);
  // Refresh only a transient busy/loading status; failures remain an explicit connection retry.
  useEffect(() => {
    if (busy || statusError || !(status?.busy || status?.state === "loading")) return;
    const timer = window.setTimeout(checkStatus, 5000);
    return () => window.clearTimeout(timer);
  }, [busy, status, statusError, checkStatus]);
  const enabled = status?.enabled === true;
  const serviceLoading = status?.state === "loading";
  const serviceBusy = status?.busy === true;
  const serviceReady = enabled && !serviceLoading && !serviceBusy && !statusError;
  const hasDraft = !!video && draft?.steps?.length > 0;
  const canViewDraft = hasDraft && busy !== "generate" && busy !== "upload";
  return <>
    <header className="upload-intro">
      <div>
        <h1>Turn instructional videos into step-by-step procedures</h1>
        <p>Upload a video to generate a bilingual draft with timestamps and links to the source footage.</p>
      </div>
      <p className="language-note"><Icon name="globe" size={16} /> English + Bahasa Melayu</p>
    </header>
    <ol className="workflow-strip" aria-label="Workflow overview">
      {["Upload", "Generate", "Review & export"].map((label, index) => {
        const stage = draft ? 2 : video ? 1 : 0;
        return <li key={label} className={"workflow-item " + (stage > index ? "complete" : stage === index ? "current" : "")}
          aria-current={stage === index ? "step" : undefined}>
          <span>{stage > index ? <Icon name="check" size={13} /> : index + 1}</span>{label}
        </li>;
      })}
    </ol>
    {restoredNote && <p className="workflow-restoration-note" role="status">{restoredNote}</p>}
    {persistenceError && <p className="workflow-restoration-note" role="status">{persistenceError}</p>}
    <div className="procedure-page-grid automated-dashboard">
      <div className="procedure-workflow">
        <VideoUploader fixedLayout file={file} onSelect={setFile} onUpload={upload} busy={busy === "upload"}
          disabled={workflowDisabled} uploaded={!!video} lockedVideo={video} uploadError={uploadError}
          resetAction={<button type="button" className="button small secondary" onClick={() => setConfirmClear(true)} disabled={assistantBusy}><Icon name="refresh" size={14} />Start new video</button>} />
        <section className="card generation-card" aria-labelledby="recognition-heading">
          <div className="workflow-heading"><Icon name={hasDraft ? "check" : "sparkles"} className={hasDraft ? "complete" : undefined} size={18} /><h2 id="recognition-heading">Generate a procedure</h2></div>
          <div className="generation-card-body fixed-card-body" role="group" aria-label="Generation status" tabIndex={0}>
            {(!serviceReady && (busy !== "generate" || !serviceBusy)) && <div className="draft-service-state" aria-live="polite">
              {statusError || status?.enabled === false ? <ErrorMessage retryLabel="Retry connection" onRetry={workflowDisabled ? undefined : checkStatus}>Automated procedure service is unavailable.</ErrorMessage> :
                status == null || serviceLoading ? <CompactProgress label={serviceLoading ? "Loading recognition service" : "Checking service"}
                  status={serviceLoading ? ({
                    runtime_integrity_verification: "Verifying recognition artifacts…", verb_model_loading: "Loading verb classifier…",
                    noun_model_loading: "Loading object classifier…", action_model_loading: "Loading action classifier…",
                    cuda_transfer: "Preparing recognition device…",
                  }[status?.loading_phase] || "Loading classifier checkpoints…") : "Checking automated procedure service…"} /> :
                <p className="quiet-note" role="status">Procedure generation is currently busy.</p>}
            </div>}
            {serviceReady && !hasDraft && !generationError && busy !== "generate" && <p className="service-ready"><span className="status-dot" />Ready to generate</p>}
            {generationError && !hasDraft && <ErrorMessage onRetry={workflowDisabled || !serviceReady ? undefined : generate}><strong>Procedure generation could not be completed.</strong>
              {generationError.length > 120 ? <details><summary>Error details</summary><p>{generationError}</p></details> : <p>{generationError}</p>}</ErrorMessage>}
            {busy === "generate" && <GenerationProgress progress={generationProgress} />}
            {canViewDraft && <div className="procedure-ready" role="status"><span className="ready-check"><Icon name="check" size={18} /></span><div><strong>Procedure ready</strong><p>{draft.steps.length} bilingual {draft.steps.length === 1 ? "step" : "steps"} ready for review</p></div><span className="badge status-draft">Human review required</span></div>}
            <DraftSaveStatus savedDraft={savedDraft} retrySave={retrySave} disabled={workflowDisabled} />
            {generationError && hasDraft && <details className="previous-generation-error">
              <summary>Previous generation attempt failed</summary><p>{generationError}</p>
            </details>}
            {!canViewDraft && busy !== "generate" && !generationError && !statusError && status?.enabled !== false && <p className="micro-note"><Icon name="info" size={14} />Available after procedure generation.</p>}
          </div>
          <div className="generation-actions"><button className={hasDraft ? "button primary completed" : "button primary"} disabled={hasDraft || !video || !!file || workflowDisabled || !serviceReady} onClick={generate}>{hasDraft ? <><Icon name="check" size={17} />Procedure generated</> : <><Icon name="sparkles" size={18} />Generate bilingual procedure</>}</button><button type="button" className="button secondary" disabled={!canViewDraft} onClick={() => navigate("/procedure-preview")}>View Generated Procedure <Icon name="arrow" size={16} /></button></div>
        </section>
        {busy === "upload" && !video && <div className="workflow-reset"><button type="button" className="button secondary" onClick={() => setConfirmClear(true)}>Start new video</button></div>}
        {confirmClear && <WorkflowResetDialog onClose={() => setConfirmClear(false)} onConfirm={() => { clearWorkflow(); setConfirmClear(false); navigate("/?workflow=preview", { replace: true }); }} />}
      </div>
    <aside className="procedure-sidebar upload-support" aria-label="Procedure workspace information">
      <section className="card step-information" aria-labelledby="step-information-heading">
        <h2 id="step-information-heading">Each step includes</h2>
        <ul>
          <li><Icon name="globe" size={15} /> English + Bahasa Melayu</li>
          <li><Icon name="clock" size={15} /> Timestamps + source footage</li>
          <li><Icon name="list" size={15} /> Tools, targets + precautions</li>
        </ul>
        <p><Icon name="shield" size={15} /> Auto-saved drafts. Human review required.</p>
      </section>
      <Link className="card legacy-link" to="/?workflow=jobs" aria-label="Open saved-job workflow">
        <Icon name="workflow" size={17} />
        <span><strong>Saved-job workflow</strong><small>Resume saved work or check job progress.</small></span>
        <Icon name="arrow" size={16} />
      </Link>
      <section className="card processing-guidance" aria-labelledby="processing-guidance-heading">
        <h2 id="processing-guidance-heading"><Icon name="info" size={16} /> While processing</h2>
        <p>You can visit other pages while processing. No automatic request retries.</p>
      </section>
    </aside>
    </div>
  </>;
}
