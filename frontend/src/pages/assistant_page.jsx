import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { listAssistantSources } from "../api/assistant";
import { getProcedure } from "../api/procedures";
import ProcedureAssistant from "../components/procedure_assistant";
import { ErrorMessage, Icon } from "../components/common";
import CompactProgress from "../components/compact_progress";
import { useAutomatedWorkflow } from "../state/automated_workflow";

export default function AssistantPage() {
  const [params, setParams] = useSearchParams();
  const workflow = useAutomatedWorkflow();
  const { assistantContext, assistantSource, selectedStep, setSelectedStep, setAssistantSource, draftChat, setDraftChat,
    previewVersion, handleAssistantBusy, busy, file, video, assistantBusy } = workflow;
  const source = params.get("context") === "draft" ? "draft" : params.get("procedure") ||
    (params.get("scope") === "all" ? "all" : assistantSource);
  const draftMode = source === "draft";
  const selected = draftMode || source === "all" ? "" : source;
  const [options, setOptions] = useState([]);
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [detail, setDetail] = useState(null);
  const [sourceError, setSourceError] = useState("");
  useEffect(() => { if (source !== assistantSource) setAssistantSource(source); }, [source]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setError("");
    listAssistantSources(offset, controller.signal).then((data) => {
      if (controller.signal.aborted) return;
      setOptions((old) => {
        const combined = offset === 0 ? data.items : [...old, ...data.items];
        return [...new Map(combined.map((row) => [row.id, row])).values()];
      });
      setHasMore(data.has_more);
    }).catch((err) => { if (!controller.signal.aborted) setError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [offset, attempt]);
  useEffect(() => {
    const controller = new AbortController();
    setDetail(null); setSourceError("");
    if (selected) getProcedure(selected, controller.signal)
      .then((data) => { if (!controller.signal.aborted) setDetail(data); })
      .catch((err) => { if (!controller.signal.aborted) setSourceError(err.message); });
    return () => controller.abort();
  }, [selected, attempt]);
  const available = selected && detail?.id === selected && !options.some((row) => row.id === selected) ? [...options, detail] : options;
  const sourceReady = draftMode ? !!assistantContext : selected ? detail?.id === selected && !sourceError : !loading && !error;
  function chooseSource(value) {
    const choice = value === "__draft__" ? "draft" : value || "all";
    setAssistantSource(choice);
    setParams(choice === "draft" ? { context: "draft" } : choice === "all" ? { scope: "all" } : { procedure: choice });
  }
  return (
    <div className="assistant-workspace">
      <div className="assistant-page-intro figma-page-header"><div>
        <span className="eyebrow">Workspace</span>
        <h1>AI Assistant</h1>
        <p>Ask questions about your generated draft or saved procedures.</p></div>
      </div><div className="assistant-notice"><Icon name="shield" size={17} /><span>AI suggestions are advisory and do not modify your procedure.</span><span className="session-chat-label">Chat is not permanent</span></div>
      <div className="assistant-layout">
      <aside className="assistant-context-column context-card">
      <section className="card assistant-source-card" aria-label="Assistant source selection">
        <h2>Current context</h2>
        <div className="assistant-source-control">
          <label htmlFor="assistant-source">Answer from</label>
          <select id="assistant-source" value={draftMode ? "__draft__" : selected} onChange={(event) => chooseSource(event.target.value)}>
            <option value="">All procedures</option>
            {(assistantContext || draftMode) && <option value="__draft__">{assistantContext ? `Generated draft — ${video.filename}` : "Generated draft unavailable"}</option>}
            {selected && !available.some((row) => row.id === selected) && <option value={selected}>Selected procedure {sourceError ? "unavailable" : "loading…"}</option>}
            {available.map((row) => <option key={row.id} value={row.id}>{row.title}{row.review_status === "draft" ? " · Draft" : ""}</option>)}
          </select>
        </div>
        <p className="quiet-note">{draftMode ? "Answers use the current temporary draft only." : selected ? "Only the selected procedure will be used." : "Searches relevant records across saved procedures. Retrieval is bounded, so answers may not cover every record."}</p>
        {loading && <CompactProgress label="Loading sources" status="Loading procedures…" />}
        {hasMore && <button className="button small secondary" disabled={loading || !!error} onClick={() => setOffset(offset + 100)}>Load more procedures</button>}
        {(error || sourceError) && <ErrorMessage onRetry={() => setAttempt((n) => n + 1)}>{sourceError || error}</ErrorMessage>}
      </section>
      <section className="card assistant-current-context" aria-label="Current context">
        <span className="context-document"><Icon name="document" size={23} /></span><span className="eyebrow">CURRENT CONTEXT</span>
        {draftMode ? assistantContext ? <>
          <h2>{video.filename}</h2><p>Generated draft · {assistantContext.steps.length} steps</p>
          <p className="quiet-note">{workflow.savedDraft?.status === "saved" ? "Saved draft" : "Not saved"} · Human review required</p>
          <Link className="button small secondary" to="/procedure-preview">View generated procedure</Link>
        </> : <><h2>Generated draft unavailable</h2><p>Generate a procedure first to ask questions about it.</p><Link className="text-link" to="/?workflow=preview">Go to Upload</Link></> :
          <><h2>{selected ? `Saved procedure — ${detail?.title || (sourceError ? "Unavailable" : "Selected source")}` : "All saved procedures"}</h2>
          {selected && detail && <Link className="button secondary" to={`/procedures/${selected}`}>View procedure<Icon name="arrow" size={14} /></Link>}{selected && !detail && !sourceError ? <CompactProgress key={selected} label="Loading selected procedure" status="Reading saved procedure data…" /> :
            <p className="quiet-note">{selected ? `Review status: ${detail?.review_status || "unavailable"}` : "Relevant stored procedures are retrieved for each question."}</p>}</>}
        {!!busy && <p className="quiet-note" role="status">The video workflow is still processing. Questions will be available when it finishes.</p>}
      </section>
      {draftMode && assistantContext && <div className="context-step-focus"><label htmlFor="context-step-focus">Focus on a step</label><select id="context-step-focus" value={selectedStep || ""} disabled={assistantBusy || !sourceReady || !!busy || !!file} onChange={(event) => setSelectedStep(event.target.value ? Number(event.target.value) : null)}><option value="">Whole draft</option>{assistantContext.steps.map((step) => <option key={step.step} value={step.step}>Step {step.step}</option>)}</select></div>}
      <p className="context-help"><Icon name="info" size={16} />Context stays explicit. Temporary drafts are never silently combined with saved procedures.</p>
      </aside>
      {draftMode ? <ProcedureAssistant key={`draft:${previewVersion}`} title="Conversation about this draft" showStepFocus={false} draftContext={assistantContext}
        selectedStep={selectedStep} onSelectedStepChange={setSelectedStep} conversation={{ state: draftChat, setState: setDraftChat }}
        draftStepPath={(step) => `/procedure-preview#draft-step-${step}`} onBusyChange={handleAssistantBusy}
        disabled={!sourceReady || !!busy || !!file} /> :
        <ProcedureAssistant key={`${selected || "all"}:${detail?.updated_at || ""}`} procedureId={selected || null}
          reviewStatus={detail?.review_status} disabled={!sourceReady || !!busy} onBusyChange={handleAssistantBusy} />}
      </div>
    </div>
  );
}
