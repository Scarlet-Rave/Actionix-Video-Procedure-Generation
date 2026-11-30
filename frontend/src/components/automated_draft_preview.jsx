import { draftTime } from "../utils/draft_time";
import StepVideo from "./step_video";
import OrganizationNotice, { organizationRole } from "./organization_notice";

export default function AutomatedDraftPreview({ draft, selectedStep, videoId }) {
  const organized = draft.steps.every((step) => step.organization);
  const count = (role) => draft.steps.filter((step) => step.organization?.role === role).length;
  return <section className="draft-preview" aria-labelledby="draft-preview-heading">
    <div className="draft-review-warning"><strong>AI-generated draft — human review required</strong><p>Check the sequence, translations, tools, and precautions against the original video. This preview is read-only. Use the saved Procedure Reviewer to edit a saved draft.</p></div>
    <div className="section-heading section-title"><div><span className="eyebrow">03 / REVIEW DRAFT</span><h2 id="draft-preview-heading">Bilingual procedure</h2><p>Read each step in English and Bahasa Melayu.</p></div><span className="badge">Read-only</span></div>
    {organized && <p className="quiet-note">{count("primary_operation")} primary operations; {count("supporting_observation")} linked supporting observations; {count("standalone_observation")} standalone observations; {count("unclassified_event")} unclassified events. All {draft.steps.length} original source events are retained in chronological order.</p>}
    <ol className="draft-step-list">
      {draft.steps.map((step) => <li key={step.step} id={`draft-step-${step.step}`} tabIndex={-1} className={`draft-step preview-step ${selectedStep === step.step ? "draft-step-selected" : ""}`}>
        <div className="step-copy">
        <div className="draft-step-heading"><div className="draft-step-label"><span className="draft-step-number" aria-hidden="true">{String(step.step).padStart(2, "0")}</span><h3>{organized ? `${organizationRole(step.organization)} · source step ${step.step}` : `Step ${step.step}`}</h3></div><span className="draft-timestamp">{draftTime(step.start)} – {draftTime(step.end)}</span>{selectedStep === step.step && <span className="badge linked-step-badge">Linked from Assistant</span>}
        </div>
        {organized && <><p className="quiet-note">Recognized action: {step.detected_action.label}</p><OrganizationNotice metadata={step.organization} /></>}
        <div className="draft-languages">
          <div><h4>English</h4><p lang="en">{step.english}</p></div>
          <div><h4>Bahasa Melayu</h4><p lang="ms">{step.malay}</p></div>
        </div>
        <dl className="draft-details">
          <div><dt>Tool</dt><dd>{step.tool || "None"}</dd></div>
          <div><dt>Target</dt><dd>{step.target || "Not recorded"}</dd></div>
          <div><dt>Precaution</dt><dd>{step.precaution || "None"}</dd></div>
        </dl>
        {step.support_level && <p className="quiet-note">{step.support_level === "multi_window" ? "Supported across multiple windows" : "Supported within one window"}</p>}
        </div>
        <StepVideo videoId={videoId} start={step.start} end={step.end} />
      </li>)}
    </ol><div className="preview-end-note"><span>Your review matters. AI-generated instructions are a starting point, not a final SOP.</span></div>
  </section>;
}
