import { useState } from "react";
import { Icon } from "./common";
import EvidencePanel from "./evidence_panel";
import StepVideo from "./step_video";
import OrganizationNotice, { organizationRole, organizationMessages } from "./organization_notice";
import { stepReviewReasons, timeRange } from "../utils/format";
const fields = ["instruction", "action", "tool", "target"];
export default function ProcedureStepCard({
  step,
  videoId,
  tools,
  editing,
  onEdit,
  onCancel,
  onSave,
  onMove,
  first,
  last,
  busy,
  blocked,
}) {
  const [form, setForm] = useState({});
  const reasons = stepReviewReasons(step, tools);
  const organization = step.source_references?.draft_organization;
  function edit() {
    setForm(Object.fromEntries(fields.map((key) => [key, step[key]])));
    onEdit();
  }
  return (
    <article
      id={`source-step-${step.id}`}
      className={`card step-card saved-step ${reasons.length ? "needs-review" : ""} ${editing ? "step-editing" : ""}`}
      aria-labelledby={`step-${step.id}`}
    >
      <div className="step-top">
        <span className="step-index">
          {String(step.step_number).padStart(2, "0")}
        </span>
        <div className="step-heading">
          <h2 id={`step-${step.id}`}>Step {step.step_number}</h2>
          <span>{timeRange(step.start_time, step.end_time)}</span>
        </div>
        <div className="step-controls">
          <button
            type="button"
            className="icon-button"
            aria-label={`Move Step ${step.step_number} up`}
            title="Move up"
            disabled={first || busy || blocked}
            onClick={() => onMove(-1)}
          >
            <Icon name="up" size={18} />
          </button>
          <button
            type="button"
            className="icon-button"
            aria-label={`Move Step ${step.step_number} down`}
            title="Move down"
            disabled={last || busy || blocked}
            onClick={() => onMove(1)}
          >
            <Icon name="down" size={18} />
          </button>
          {!editing && (
            <button
              className="button small secondary"
              disabled={busy || blocked}
              onClick={edit}
            >
              <Icon name="edit" size={14} />
              Edit step
            </button>
          )}
        </div>
      </div>
      {editing ? (
        <form
          className="edit-form"
          onSubmit={(event) => {
            event.preventDefault();
            onSave(form);
          }}
        >
          <p className="quiet-note">
            Edit the instruction and descriptive wording. Machine evidence
            remains read-only.
          </p>
          {fields.map((key) => (
            <label key={key} htmlFor={`${step.id}-${key}`}>
              {key[0].toUpperCase() + key.slice(1)}
              {key === "instruction" ? (
                <textarea
                  id={`${step.id}-${key}`}
                  value={form[key] || ""}
                  onChange={(event) =>
                    setForm({ ...form, [key]: event.target.value })
                  }
                  required
                  rows={3}
                  maxLength={65535}
                  disabled={busy}
                />
              ) : (
                <input
                  id={`${step.id}-${key}`}
                  value={form[key] || ""}
                  onChange={(event) =>
                    setForm({ ...form, [key]: event.target.value })
                  }
                  maxLength={
                    key === "tool" ? 255 : key === "target" ? 512 : 65535
                  }
                  disabled={busy}
                />
              )}
            </label>
          ))}
          <div className="button-row">
            <button
              className="button primary"
              disabled={busy || !form.instruction?.trim()}
            >
              {busy ? "Saving…" : "Save step"}
            </button>
            <button
              type="button"
              className="button secondary"
              onClick={onCancel}
              disabled={busy}
            >
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <div className="saved-step-body">
          <div className="step-copy">
          <div className="instruction-block">
            <span className="instruction-label">English {organization && organization.role !== "primary_operation" ? "observation" : "instruction"} <span className="quiet-tag">{organization ? organizationRole(organization) : "Executable step"}</span></span>
            <p className="step-instruction">{step.instruction}</p>
          </div>
          {step.instruction_ms && <div className="instruction-block translation"><span className="instruction-label">Malay instruction</span><p lang="ms" className="step-instruction"><strong>Malay:</strong> {step.instruction_ms}</p></div>}
          <OrganizationNotice metadata={organization} />
          {(step.warnings || []).filter((warning) => !organizationMessages(organization).includes(warning)).map((warning, index) => <p className="review-tag" key={index}>{warning}</p>)}
          <dl className="step-fields">
            {step.precaution && <div><dt>Precaution</dt><dd>{step.precaution}</dd></div>}
            <div>
              <dt>Action</dt>
              <dd>{step.action || "Not specified"}</dd>
            </div>
            <div>
              <dt>Tool</dt>
              <dd>{step.tool || "Not specified"}</dd>
            </div>
            <div>
              <dt>Target</dt>
              <dd>{step.target || "Not specified"}</dd>
            </div>
          </dl>
          </div>
          <StepVideo videoId={videoId} start={step.start_time} end={step.end_time} />
        </div>
      )}
      <div className="evidence-tags">
        {!organization && (step.confidence_level ? <span className={`confidence confidence-${step.confidence_level}`}>
          {step.confidence_level} evidence confidence
        </span> : <span className="quiet-note">Evidence confidence not recorded</span>)}
        {reasons.length > 0 && (
          <span className="review-tag" title={reasons.join("; ")}>
            <Icon name="info" size={14} />
            Review recommended
          </span>
        )}
      </div>
      {step.semantic_consistency?.status === "SEMANTIC_DISAGREEMENT" && (
        <p className="review-tag">
          <Icon name="info" size={14} />
          Semantic disagreement. Review the linked visual evidence before approving.
        </p>
      )}
      <EvidencePanel step={step} />
    </article>
  );
}
