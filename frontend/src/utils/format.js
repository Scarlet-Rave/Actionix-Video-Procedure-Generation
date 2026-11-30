export const time = (value) =>
  Number.isFinite(value) ? `${value.toFixed(2)} s` : "Not available";
export const timeRange = (start, end) =>
  `${Number(start).toFixed(2)}–${Number(end).toFixed(2)} s`;
export function fileSize(value) {
  return value < 1048576
    ? `${(value / 1024).toFixed(1)} KB`
    : `${(value / 1048576).toFixed(1)} MB`;
}
export function date(value) {
  if (!value) return "Not available";
  const parsed = new Date(
    /Z$|[+-]\d\d:\d\d$/.test(value) ? value : `${value}Z`,
  );
  return Number.isNaN(parsed.getTime())
    ? "Not available"
    : parsed.toLocaleDateString(undefined, {
        day: "numeric",
        month: "short",
        year: "numeric",
      });
}
export const stages = {
  object_discovery: "Discovering objects and tools",
  hand_object_detection: "Detecting hands and objects",
  hoi_evidence: "Analyzing human-object interactions",
  motion_segmentation: "Analyzing temporal motion",
  visual_interpretation: "Interpreting actions",
  procedure_reasoning: "Generating procedure",
  document_generation: "Preparing documents",
};
export const isActiveJob = (job) =>
  job && ["queued", "processing"].includes(job.status);
export function stepReviewReasons(step, tools = []) {
  return [
    step.review_recommended && "Review recommended by the evidence record",
    step.confidence_level === "low" && "Low evidence confidence",
    step.uncertainty?.trim() && "Uncertainty recorded",
    step.semantic_consistency?.status === "SEMANTIC_DISAGREEMENT" &&
      "Semantic disagreement with linked visual evidence",
    tools.some((t) => t.identity_status === "unresolved") &&
      "Tool identity unresolved",
  ].filter(Boolean);
}
export function videoError(file) {
  const configured = Number(import.meta.env.VITE_MAX_UPLOAD_BYTES);
  const limit =
    Number.isFinite(configured) && configured > 0 ? configured : 536870912;
  if (!file) return "Choose a video first.";
  if (!/\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(file.name))
    return "Choose an MP4, MOV, MKV, AVI, WebM or M4V video.";
  if (!file.size) return "The selected file is empty.";
  if (file.size > limit)
    return `Choose a video smaller than ${fileSize(limit)}.`;
  return "";
}
