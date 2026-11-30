import { useEffect, useId, useRef, useState } from "react";
import CompactProgress from "./compact_progress";
import { Link } from "react-router-dom";
import { askProcedure, askDraftProcedure } from "../api/assistant";
import { Icon } from "./common";
import { timeRange } from "../utils/format";
import { draftTime } from "../utils/draft_time";

export default function ProcedureAssistant({ procedureId = null, reviewStatus, disabled = false, title = "Conversation",
  draftContext, selectedStep = null, onSelectedStepChange, focusRequest = 0, onBusyChange, conversation, draftStepPath, showStepFocus = true }) {
  const preview = draftContext !== undefined;
  const unavailable = disabled || (preview && !draftContext);
  const identity = useId(), composer = useRef(null);
  const [localConversation, setLocalConversation] = useState({ question: "", messages: [], error: "", failed: null });
  const chat = conversation?.state || localConversation;
  const changeChat = conversation?.setState || setLocalConversation;
  const { question, messages, error, failed } = chat;
  const setField = (field, value) => changeChat((current) => ({ ...current,
    [field]: typeof value === "function" ? value(current[field]) : value }));
  const setQuestion = (value) => setField("question", value), setMessages = (value) => setField("messages", value);
  const setError = (value) => setField("error", value), setFailed = (value) => setField("failed", value);
  const [busy, setBusy] = useState(false);
  const pending = useRef(null);
  const inFlightQuestion = useRef(null);
  const transcript = useRef(null);
  useEffect(() => () => {
    if (pending.current) {
      pending.current.abort();
      if (conversation && inFlightQuestion.current) {
        const request = inFlightQuestion.current;
        conversation.setState((current) => ({ ...current, question: request.text, failed: request,
          error: "The last question was interrupted when you left this page. Retry it manually if needed." }));
      }
    }
    onBusyChange?.(false);
  }, []);
  useEffect(() => {
    if (preview && focusRequest && selectedStep) {
      setQuestion(`Explain Step ${selectedStep}.`);
      composer.current?.focus();
    }
  }, [focusRequest]);
  useEffect(() => {
    if (transcript.current) transcript.current.scrollTop = transcript.current.scrollHeight;
  }, [messages, busy]);

  async function submit(event) {
    event.preventDefault();
    const text = question.trim();
    await ask(text, selectedStep);
  }
  async function ask(text, step, retry = false) {
    if (!text || unavailable || pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    inFlightQuestion.current = { text, step };
    setBusy(true); onBusyChange?.(true); setError(""); setFailed(null); setQuestion("");
    if (!retry) setMessages((previous) => [...previous, { role: "user", text }]);
    try {
      const answer = preview ? await askDraftProcedure(draftContext, text, step, controller.signal) :
        await askProcedure(procedureId, text, controller.signal);
      if (!controller.signal.aborted)
        setMessages((previous) => [...previous, { role: "assistant", text: answer.answer, sources: answer.sources,
          draftSources: answer.draft_sources, limited: answer.context_limited, retrieved: answer.retrieved_procedures }]);
    } catch (err) {
      if (!controller.signal.aborted) { setError(err.message); setQuestion(text); setFailed({ text, step }); }
    } finally {
      if (!controller.signal.aborted) { setBusy(false); pending.current = null; inFlightQuestion.current = null; onBusyChange?.(false); }
    }
  }
  return (
    <section className={`card assistant-card ${preview ? "preview-assistant" : ""}`} aria-labelledby={`${identity}-heading`}>
      <div className="conversation-heading"><span className="square-icon"><Icon name="bot" size={19} /></span><h2 id={`${identity}-heading`}>{title}</h2><span className="quiet-tag">Grounded answers</span></div>
      <p className="quiet-note">{preview ? "Answers use this preview only. Suggestions do not change your draft." : procedureId ? "Answers use the selected saved procedure only." : "Answers are grounded in your saved procedures."}</p>
      {preview && !draftContext && <p className="assistant-empty">Generate a procedure first to ask questions about it.</p>}
      {preview && draftContext && <>
        <p className="assistant-draft">Advisory answers — human review required. The generated preview is read-only.</p>
        {showStepFocus && <><label className="assistant-step-label" htmlFor={`${identity}-step`}>Focus on a step</label>
        <select id={`${identity}-step`} className="assistant-step-select" value={selectedStep || ""} disabled={busy || unavailable}
          onChange={(event) => onSelectedStepChange?.(event.target.value ? Number(event.target.value) : null)}>
          <option value="">Whole draft</option>{draftContext.steps.map((step) => <option key={step.step} value={step.step}>Step {step.step}</option>)}
        </select></>}

      </>}
      {procedureId && reviewStatus === "draft" && <p className="assistant-draft">This procedure is a draft and still needs human review.</p>}
      <div ref={transcript} className="assistant-messages" role="log" aria-label="Procedure conversation" aria-live="polite" aria-relevant="additions" tabIndex={0}>
        {!messages.length && (!preview || draftContext) && <div className="assistant-welcome"><span className="assistant-emblem"><Icon name="bot" size={28} /></span><h3>{preview ? "Ask about this draft" : procedureId ? "Ask about this procedure" : "Ask about saved procedures"}</h3><p className="assistant-empty">{preview ? "Ask about a step, a recorded tool, or wording you would like explained. Suggested questions fill the box; click Ask to send." : procedureId ? "Try “What tools are recorded?” or “What is uncertain in step 1?”" : "Ask which procedures mention a tool or target, or select a procedure to ask about a particular step."}</p></div>}
        {messages.map((message, index) => (
          <div className={`assistant-message ${message.role}`} key={index}>
            <span className="assistant-role"><span className={`message-avatar ${message.role === "user" ? "user-avatar" : ""}`} aria-hidden="true">{message.role === "user" ? "Y" : <Icon name="sparkles" size={14} />}</span>{message.role === "user" ? "You" : preview ? "AI assistant response · advisory" : "Assistant"}</span>
            <p>{message.text}</p>
            {message.draftSources?.length > 0 && <ul className="assistant-sources" aria-label="Preview answer sources">
              {message.draftSources.map((source, i) => <li key={i}>{source.step_number == null ? <span>Current preview · video information</span> :
                <Link to={draftStepPath ? draftStepPath(source.step_number) : `#draft-step-${source.step_number}`} onClick={() => onSelectedStepChange?.(source.step_number)}>
                  Step {source.step_number} · {draftTime(source.start_time)} – {draftTime(source.end_time)}
                </Link>}</li>)}
            </ul>}
            {message.sources?.length > 0 && <ul className="assistant-sources" aria-label="Answer sources">
              {message.sources.map((source, i) => <li key={i}><Link to={`/procedures/${source.procedure_id}${source.step_id ? `#source-step-${source.step_id}` : ""}`}>
                <Icon name="document" size={12} /><span>{source.procedure_title || "Source procedure"}{source.step_id ? ` · Step ${source.step_number} · ${timeRange(source.start_time, source.end_time)}` : " · Overview"}{source.review_status === "draft" ? " · Draft" : ""}</span>
              </Link></li>)}
            </ul>}
            {message.limited && <p className="assistant-retrieval-note">{message.sources?.length
              ? `Sources from ${new Set(message.sources.map((source) => source.procedure_id)).size} cited ${new Set(message.sources.map((source) => source.procedure_id)).size === 1 ? "procedure" : "procedures"}.`
              : "No supporting sources were returned."} Other records may contain additional information.</p>}
          </div>
        ))}
      </div>
      {busy && <CompactProgress className="assistant-loading" label="AI Assistant"
        status={preview ? "Reading the current draft…" : procedureId ? "Reading the saved procedure…" : "Reading saved procedures…"} />}
      {error && <div className="assistant-error" role="alert"><p>{error}</p>
        {failed && <button type="button" className="button small secondary" disabled={busy || unavailable} onClick={() => ask(failed.text, failed.step, true)}>Retry question</button>}
      </div>}
      {preview && draftContext && <div className="composer-quick-actions">        <div className="assistant-quick-actions" role="group" aria-label="Suggested questions">
          {[
            ["Summarize procedure", "Summarize this procedure."],
            ["List tools", "Which tools are recorded in this procedure?"],
            ["Review precautions", "List precautions."],
            ["Simplify instructions", selectedStep ? `Suggest simpler English and Malay wording for Step ${selectedStep}, preserving all recorded facts.` : "Suggest simpler English and Malay wording, preserving all recorded facts."],
            ["Explain selected step", selectedStep ? `Explain Step ${selectedStep}.` : null],
          ].map(([label, text]) => <button key={label} type="button" className="button small secondary" disabled={busy || unavailable || !text}
            onClick={() => { setQuestion(text); composer.current?.focus(); }}>{label}</button>)}
        </div></div>}
      <form onSubmit={submit} className="assistant-form">
        <label htmlFor={`${identity}-question`}>Your question</label>
        <textarea id={`${identity}-question`} ref={composer} value={question} onChange={(event) => setQuestion(event.target.value)}
          maxLength={2000} rows={3} disabled={busy || unavailable} placeholder={preview ? "Ask a question about this draft..." : procedureId ? "Ask a question about this procedure..." : "Ask a question about your saved procedures..."} />
        <button className="button primary full-width" disabled={!question.trim() || busy || unavailable}>
          <Icon name="send" size={16} />{busy ? "Answering…" : "Ask"}
        </button>
      </form>
      <p className="quiet-note assistant-footnote">{unavailable ? (preview ? "Questions are available after generation finishes and this draft is ready." : "Wait until the selected source is available before asking.") : conversation ? "Check the linked sources. Chat stays in memory while you navigate; reload clears the conversation. Each question is answered independently." : "Check the linked sources. Chat clears when you leave or change source; each question is answered independently."}</p>
    </section>
  );
}
