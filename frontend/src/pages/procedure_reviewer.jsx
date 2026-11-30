import { useEffect, useState } from "react";
import { Link, useParams, useLocation } from "react-router-dom";
import {
  getProcedure,
  updateProcedure,
  updateStep,
  reorderSteps,
  approveProcedure,
  generateDocuments,
} from "../api/procedures";
import { date } from "../utils/format";
import {
  StatusBadge,
  ErrorMessage,
  LoadingState,
  EmptyState,
  Downloads,
  Icon,
} from "../components/common";
import ProcedureStepCard from "../components/procedure_step_card";
import ProcedureMetadata from "../components/procedure_metadata";
import ToolList from "../components/tool_list";
import CompanyTemplateExport from "../components/company_template_export";
import CompactProgress from "../components/compact_progress";
function evidenceText(value) {
  return typeof value === "string"
    ? value
    : value?.observation ||
        value?.description ||
        value?.uncertainty ||
        JSON.stringify(value);
}
export default function ProcedureReviewer() {
  const { procedureId } = useParams();
  const location = useLocation();
  const [data, setData] = useState(null),
    [loading, setLoading] = useState(true),
    [error, setError] = useState(""),
    [notice, setNotice] = useState(""),
    [busy, setBusy] = useState(""),
    [editing, setEditing] = useState(null),
    [attempt, setAttempt] = useState(0);
  const [mutationProgress, setMutationProgress] = useState(null);
  useEffect(() => {
    if (!loading && data && location.hash.startsWith("#source-step-")) {
      document.getElementById(location.hash.slice(1))?.scrollIntoView?.({ block: "start" });
    }
  }, [loading, data?.id, location.hash]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setData(null);
    setError("");
    setNotice("");
    setEditing(null);
    getProcedure(procedureId, controller.signal)
      .then(setData)
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [procedureId, attempt]);
  useEffect(() => {
    if (!editing) return;
    function warn(event) {
      event.preventDefault();
      event.returnValue = "";
    }
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [editing]);
  async function mutate(name, operation, message) {
    const operationId = crypto.randomUUID();
    setMutationProgress({ operationId, procedureId, name, completed: 0 });
    setBusy(name);
    setError("");
    setNotice("");
    let saved = false;
    try {
      const current = await operation();
      saved = true;
      setMutationProgress((current) => current?.operationId === operationId ? { ...current, completed: 1 } : current);
      setData(current);
      setEditing(null);
      setData(await getProcedure(procedureId));
      setNotice(message);
    } catch (err) {
      setError(
        saved
          ? `The change was saved, but refreshing failed. ${err.message}`
          : err.message,
      );
    } finally {
      setMutationProgress((current) => current?.operationId === operationId ? null : current);
      setBusy("");
    }
  }
  function move(index, direction) {
    const ids = data.steps.map((step) => step.id);
    [ids[index], ids[index + direction]] = [ids[index + direction], ids[index]];
    mutate(
      "order",
      () => reorderSteps(procedureId, ids),
      "Step order updated. Evidence times are unchanged; approval is required again.",
    );
  }
  if (loading) return <LoadingState label="Loading procedure and evidence…" />;
  if (!data)
    return (
      <>
        <div className="page-intro">
          <span className="eyebrow">PROCEDURE REVIEW</span>
          <h1>Unable to load procedure</h1>
        </div>
        <ErrorMessage onRetry={() => setAttempt((n) => n + 1)}>
          {error}
        </ErrorMessage>
        <Link className="text-link" to="/procedures">
          Back to procedures
        </Link>
      </>
    );
  const disabled = Boolean(busy || editing);
  return (
    <>
      <nav className="breadcrumb" aria-label="Breadcrumb">
        <Link to="/procedures">Procedures</Link>
        <span aria-hidden="true">›</span>
        <span aria-current="page">{data.title}</span>
      </nav>
      <div className="review-intro">
        <div>
          <div className="button-row">
            <span className="eyebrow">INTERACTIVE STEP REVIEWER</span>
            <StatusBadge status={data.review_status} />
          </div>
          <h1>{data.title}</h1>
          <p className="review-meta"><span><Icon name="clock" size={15} />Created {date(data.created_at)}</span><span>{data.reviewed_at ? "Reviewed " + date(data.reviewed_at) : "Not reviewed yet"}</span><span>{data.steps.length} evidence steps</span></p>
        </div>
        <Link className="button secondary review-assistant-link" to={`/assistant?procedure=${data.id}`} aria-disabled={disabled}
          onClick={(event) => { if (disabled) event.preventDefault(); }}>
          <Icon name="chat" size={17} />Ask AI about this procedure
        </Link>
      </div>
      {error && <ErrorMessage>{error}</ErrorMessage>}
      {busy && busy !== "documents" && mutationProgress?.procedureId === procedureId &&
        <CompactProgress label={{metadata:"Saving procedure details",step:"Saving step",order:"Updating step order",approve:"Approving procedure"}[busy] || "Updating procedure"}
          operationId={mutationProgress.operationId} percentage={mutationProgress.completed * 50}
          status={mutationProgress.completed ? "Refreshing saved procedure…" : "Saving changes…"} />}
      {notice && (
        <div className="success-message" role="status">
          <Icon name="check" size={18} />
          {notice}
        </div>
      )}
      {data.review_recommended && (
        <div className="review-banner">
          <Icon name="info" />
          <div>
            <strong>Human review recommended</strong>
            <p>
              Some evidence is uncertain, low-confidence, or linked to an
              unresolved tool identity. Approval preserves these observations.
            </p>
            {data.review_reasons?.includes("semantic_disagreement") && (
              <p>Some step wording differs from its linked visual interpretation. Review the step evidence before approving.</p>
            )}
          </div>
        </div>
      )}
      <div className="review-layout">
        <div className="main-column">
          <ProcedureMetadata
            procedure={data}
            editing={editing === "metadata"}
            onEdit={() => setEditing("metadata")}
            onCancel={() => setEditing(null)}
            onSave={(values) =>
              mutate(
                "metadata",
                () => updateProcedure(procedureId, values),
                "Details saved. Changed content returns to draft and needs document regeneration.",
              )
            }
            busy={!!busy}
            blocked={!!editing}
          />
          <div className="steps-section-heading">
            <div>
              <span className="eyebrow">PROCEDURE WORDING</span>
              <h2>Review each step</h2>
            </div>
            <span className="muted">{data.steps.length} steps</span>
          </div>
          {data.steps.length ? (
            data.steps.map((step, index) => (
              <ProcedureStepCard
                key={step.id}
                step={step}
                videoId={data.video_id}
                tools={data.tools}
                editing={editing === step.id}
                onEdit={() => setEditing(step.id)}
                onCancel={() => setEditing(null)}
                onSave={(values) =>
                  mutate(
                    "step",
                    () => updateStep(procedureId, step.id, values),
                    "Step saved. Changed content returns to draft and needs document regeneration.",
                  )
                }
                onMove={(direction) => move(index, direction)}
                first={index === 0}
                last={index === data.steps.length - 1}
                busy={!!busy}
                blocked={!!editing}
              />
            ))
          ) : (
            <EmptyState title="No steps recorded">
              There are no procedure steps to review.
            </EmptyState>
          )}
          <section className="card original-card">
            <details>
              <summary>
                Original AI draft{" "}
                <span className="quiet-tag">Preserved source</span>
              </summary>
              {data.original_ai ? (
                <div className="original-content">
                  <p className="quiet-note">
                    Original machine wording is shown verbatim for comparison.
                    Editing the procedure does not overwrite this draft.
                  </p>
                  <h3>{data.original_ai.title}</h3>
                  <p>{data.original_ai.summary}</p>
                  <ol>
                    {data.original_ai.steps.map((step) => (
                      <li key={step.step_number}>
                        <strong>Original Step {step.step_number}</strong>
                        <p>{step.instruction}</p>
                        <small>
                          Action: {step.action} · Tool: {step.tool} · Target:{" "}
                          {step.target}
                        </small>
                      </li>
                    ))}
                  </ol>
                </div>
              ) : (
                <p className="quiet-note">
                  The original AI source is unavailable. No replacement has been
                  inferred.
                </p>
              )}
            </details>
          </section>
          {data.supporting_transitions.length > 0 && (
            <section className="card observation-card supporting-card">
              <details>
              <summary><span>Supporting transitions</span><span className="quiet-tag">{data.supporting_transitions.length} observations</span></summary>
              <p className="quiet-note">
                Supporting observations, not standalone instructions.
              </p>
              <ul className="observation-list">
                {data.supporting_transitions.map((item, i) => (
                  <li key={i}>
                    <p>{evidenceText(item)}</p>
                    {typeof item === "object" && item?.uncertainty && (
                      <p className="muted">Uncertainty: {item.uncertainty}</p>
                    )}
                  </li>
                ))}
              </ul>
              </details>
            </section>
          )}
          <section className="card observation-card unresolved-card">
            <details>
            <summary><span>Unresolved observations</span><span className="quiet-tag">{data.unresolved_observations.length} · Read-only</span></summary>
            {data.unresolved_observations.length ? (
              <ul className="observation-list">
                {data.unresolved_observations.map((item, i) => (
                  <li key={i}>{evidenceText(item)}</li>
                ))}
              </ul>
            ) : (
              <p className="muted">No unresolved observations were recorded.</p>
            )}
            </details>
          </section>
        </div>
        <aside className="review-aside">
          <section className="card review-actions">
                        <h2>Review status</h2>
            <p>
              Verify the wording against the observed evidence before approving.
            </p>
            <div className="review-state">
              <span>Review status</span>
              <StatusBadge status={data.review_status} />
            </div>
            {data.reviewed_at && (
              <p className="quiet-note">Reviewed {date(data.reviewed_at)}</p>
            )}
            <button
              className="button primary full-width"
              disabled={disabled || data.review_status === "reviewed"}
              onClick={() =>
                mutate(
                  "approve",
                  () => approveProcedure(procedureId),
                  "Procedure marked as reviewed. Uncertainty remains visible; regenerate documents to include this review state.",
                )
              }
            >
              <Icon name="check" size={18} />
              {busy === "approve"
                ? "Approving…"
                : data.review_status === "reviewed"
                  ? "Procedure reviewed"
                  : "Approve Procedure"}
            </button>
            <p className="quiet-note">
              Changing wording or order returns this procedure to draft.
            </p>
            {editing && <p className="quiet-note">Save or cancel your open edit before approving or generating documents.</p>}
          </section>
          <section className="card saved-documents-panel">
            <h3><Icon name="document" size={19} />Document exports</h3>
            <p className="quiet-note">
              Exports use the current saved wording. Earlier versions and source
              evidence are retained.
            </p>
            <button
              className="button secondary full-width"
              disabled={disabled}
              onClick={() =>
                mutate(
                  "documents",
                  () => generateDocuments(procedureId),
                  "Documents updated from the current saved procedure.",
                )
              }
            >
              <Icon name="document" size={18} />
              {busy === "documents"
                ? "Preparing documents…"
                : "Generate / Update Documents"}
            </button>
            <Downloads procedure={data} />
            {busy === "documents" && mutationProgress?.procedureId === procedureId &&
              <CompactProgress label="Regenerating documents" operationId={mutationProgress.operationId}
                percentage={mutationProgress.completed * 50} status={mutationProgress.completed ? "Refreshing saved document status…" : "Creating and validating saved DOCX and PDF…"} />}
          </section>
          <section className="card saved-template-panel"><CompanyTemplateExport key={`${data.id}:${data.updated_at}`} procedureId={data.id} disabled={disabled} /></section>
          <ToolList tools={data.tools} resolution={data.tool_resolution_evidence} />
          <p className="quiet-note">
            Confidence levels describe machine evidence. They are not calibrated
            probabilities or a guarantee of correctness.
          </p>
        </aside>
      </div>
    </>
  );
}
