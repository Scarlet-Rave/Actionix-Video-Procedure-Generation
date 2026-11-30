const roles = {
  primary_operation: "Primary operation",
  supporting_observation: "Supporting observation — not a standalone instruction",
  standalone_observation: "Standalone handling observation — relationship not established",
  unclassified_event: "Unclassified event — procedural importance requires review",
};
const unavailable = {
  calibrated_confidence: "Calibrated confidence is unavailable.",
  raw_action_comparison: "Raw/fused comparison metadata is unavailable for some linked windows.",
  rank_support: "Window-rank corroboration metadata is unavailable.",
};
export function organizationRole(meta) { return roles[meta?.role]; }
export function organizationMessages(meta) {
  if (!meta) return [];
  return [roles[meta.role],
    ...(meta.role === "supporting_observation" ? [`Supports source event ${meta.primary_event_index} (original identifiers retained).`] : []),
    ...(meta.review_reasons.length ? [`Needs verification: ${meta.review_reasons.map((r) => r.message).join(" ")}`] : []),
    ...meta.metadata_unavailable.map((key) => unavailable[key])];
}
export default function OrganizationNotice({ metadata }) {
  if (!metadata) return null;
  return <aside aria-label="Recognition review information">
    <p className="quiet-note">{organizationRole(metadata)}</p>
    {metadata.role === "supporting_observation" && <p className="quiet-note">Linked to source event {metadata.primary_event_index}. Original wording and times are retained.</p>}
    {metadata.review_reasons.length > 0 && <><strong className="review-tag">Needs verification</strong>
      <ul>{metadata.review_reasons.map((reason) => <li key={reason.code}>{reason.message}</li>)}</ul></>}
    {metadata.metadata_unavailable.map((key) => <p className="quiet-note" key={key}>{unavailable[key]}</p>)}
    <p className="quiet-note">Review indicators do not establish whether the recognition is correct.</p>
  </aside>;
}
