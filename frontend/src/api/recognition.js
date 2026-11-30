import { API_BASE_URL, ApiError, request } from "./client";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MIME = { docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document", pdf: "application/pdf" };
const bodyFor = (videoId) => {
  if (!UUID.test(videoId)) throw new Error("Upload a video before generating a draft.");
  return { video_id: videoId, stride_seconds: 1.0, language: "bilingual" };
};

export function recognitionMessage(error, operation = "generation") {
  if (error?.assistantRelease) return "The AI Assistant is still finishing or releasing memory. Wait a moment and try again.";
  if (error?.name === "AbortError") return "Request cancelled.";
  const status = error?.status;
  if (status === 409) return "The recognition service is busy. Wait for the current request to finish, then try again.";
  if (status === 503) return "The recognition service is disabled or unavailable. Check the backend and try again.";
  if (status === 502) return "Bilingual generation or wording validation failed. Saved diagnostics identify the cause; this does not necessarily mean Ollama is stopped.";
  if (status === 504) return "Processing timed out. Check the backend status before trying again.";
  if (status === 404) return "The uploaded video or document is no longer available. Upload again or regenerate the export.";
  if (status === 413) return operation === "upload"
    ? "This video is too large. Choose a smaller video."
    : "Procedure details exceed the safe AI request budget. No evidence was discarded.";
  if (status === 422 || status === 400) return "The video request could not be accepted. Check the video and try again.";
  if (status === 0) return "Cannot reach the backend, or the request timed out. Check its status before trying again.";
  return operation === "upload" ? "Video upload failed. Please try again." :
    operation === "download" ? "The document could not be downloaded. Try downloading it again." :
    operation === "status" ? "Cannot verify the recognition service. Check the backend and try again." :
    operation === "generation" ? "Video analysis or draft generation failed. Check the backend and try again." :
    `${operation.toUpperCase()} export failed. Please try again.`;
}

export const recognitionStatus = (signal) => request("/recognition/status", { signal, timeout: 10000 });

// Keep only display fields in React state, rather than raw scan/model diagnostics.
export function previewDraft(raw, videoId) {
  if (raw?.format !== "CORE_DRAFT_PROCEDURE_V1" || raw.video?.video_id !== videoId ||
      !Array.isArray(raw.steps) || !raw.steps.length) throw new Error("Invalid draft response.");
  const steps = raw.steps.map((step, index) => {
    if (step.step !== index + 1 || !Number.isFinite(step.start) || !Number.isFinite(step.end) ||
        step.start < 0 || step.start >= step.end || typeof step.english !== "string" || !step.english.trim() ||
        typeof step.malay !== "string" || !step.malay.trim() || typeof step.target !== "string" ||
        (step.tool != null && typeof step.tool !== "string") ||
        (step.precaution != null && typeof step.precaution !== "string")) throw new Error("Invalid draft step.");
    let organized = {};
    if (step.organization != null) {
      const meta = step.organization;
      if (meta.policy !== "exact_target_adjacent_v1" ||
          !["primary_operation", "supporting_observation", "standalone_observation", "unclassified_event"].includes(meta.role) ||
          !Number.isInteger(step.event_index) || step.event_index < 0 || typeof step.detected_action?.label !== "string" ||
          !Number.isInteger(meta.group_number) || meta.group_number < 1 ||
          !(meta.primary_event_index === null || Number.isInteger(meta.primary_event_index) && meta.primary_event_index >= 0) ||
          !Array.isArray(meta.supporting_event_indices) || !meta.supporting_event_indices.every(Number.isInteger) ||
          !Array.isArray(meta.review_reasons) || !meta.review_reasons.every((r) => typeof r.code === "string" && typeof r.message === "string") ||
          !Array.isArray(meta.metadata_unavailable) || !meta.metadata_unavailable.every((k) => ["calibrated_confidence", "raw_action_comparison", "rank_support"].includes(k))) {
        throw new Error("Invalid draft organization metadata.");
      }
      organized = { event_index: step.event_index, detected_action: { label: step.detected_action.label },
        organization: { policy: meta.policy, role: meta.role, group_number: meta.group_number,
          primary_event_index: meta.primary_event_index, supporting_event_indices: [...meta.supporting_event_indices],
          review_reasons: meta.review_reasons.map(({ code, message }) => ({ code, message })),
          metadata_unavailable: [...meta.metadata_unavailable] } };
    }
    return { step: step.step, start: step.start, end: step.end, english: step.english, malay: step.malay,
      tool: step.tool ?? null, target: step.target, precaution: step.precaution ?? null,
      support_level: ["single_window", "multi_window"].includes(step.support_level) ? step.support_level : null, ...organized };
  });
  if (steps.some((s) => s.organization)) {
    if (steps.some((s) => !s.organization)) throw new Error("Incomplete draft organization metadata.");
    const byEvent = new Map(steps.map((s) => [s.event_index, s]));
    if (byEvent.size !== steps.length) throw new Error("Duplicate source event identity.");
    for (const s of steps) {
      const anchor = byEvent.get(s.organization.primary_event_index);
      if (s.organization.primary_event_index !== null && (!anchor || anchor.organization.role !== "primary_operation" ||
          anchor.organization.group_number !== s.organization.group_number)) throw new Error("Invalid organization source link.");
      if (s.organization.role === "supporting_observation" && !anchor) throw new Error("Missing primary operation.");
      if (s.organization.supporting_event_indices.some((i) => byEvent.get(i)?.organization.role !== "supporting_observation" ||
          byEvent.get(i)?.organization.primary_event_index !== s.organization.primary_event_index)) throw new Error("Invalid supporting observation link.");
    }
  }
  return { steps };
}

export async function generateDraft(videoId, signal, requestId, onProgress) {
  if (requestId != null && !UUID.test(requestId)) throw new Error("Invalid draft request identity.");
  const identity = requestId || crypto.randomUUID();
  let raw = await request("/recognition/generate-draft-procedure", {
    method: "POST", body: JSON.stringify(bodyFor(videoId)), signal, timeout: 30000,
    headers: { "X-Procedure-Save": "true", "X-Draft-Async": "true", "X-Draft-Request-ID": identity },
  });
  while (raw?.format === "CORE_DRAFT_TASK_V1") {
    if (raw.video_id !== videoId || !UUID.test(raw.request_id) ||
        !["processing", "completed", "failed"].includes(raw.state)) throw new Error("Invalid draft task response.");
    const effectiveId = raw.request_id;
    if (raw.progress) {
      const next = validateProgress(raw.progress, videoId, effectiveId);
      const batch = raw.language_batches;
      if (batch && Number.isInteger(batch.total_batches) && batch.total_batches > 0 && batch.total_batches <= 10000 &&
          Number.isInteger(batch.completed_batches) && batch.completed_batches >= 0 && batch.completed_batches <= batch.total_batches) {
        next.language_batches = { completed: batch.completed_batches, total: batch.total_batches };
      }
      onProgress?.(next);
    }
    if (raw.state === "failed") throw new ApiError(raw.error_message || "Draft request failed.", raw.error_status || 500);
    if (raw.state === "completed") { raw = raw.result; break; }
    await new Promise((resolve, reject) => {
      const abort = () => { clearTimeout(timer); reject(new DOMException("Request cancelled", "AbortError")); };
      const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); resolve(); }, 1000);
      if (signal?.aborted) abort(); else signal?.addEventListener("abort", abort, { once: true });
    });
    raw = await request(`/recognition/draft-tasks/${effectiveId}?video_id=${videoId}`, { signal, timeout: 10000 });
  }
  const preview = previewDraft(raw, videoId);
  return { ...preview, duration_seconds: Number.isFinite(raw.video.duration_seconds) && raw.video.duration_seconds > 0 ? raw.video.duration_seconds : null,
    ...(Object.hasOwn(raw, "save_receipt") ? { saveReceipt: UUID.test(raw.save_receipt) ? raw.save_receipt : null } : {}) };
}

export async function draftProgress(videoId, requestId, signal) {
  if (!UUID.test(videoId) || !UUID.test(requestId)) throw new Error("Invalid progress identity.");
  const raw = await request(`/recognition/draft-progress?video_id=${videoId}&request_id=${requestId}`, { signal, timeout: 10000 });
  return validateProgress(raw, videoId, requestId);
}

function validateProgress(raw, videoId, requestId) {
  const phases = ["preparing", "recognition", "organizing", "language", "preview", "completed", "failed", "cancelled"];
  if (raw?.video_id !== videoId || raw.request_id !== requestId || !phases.includes(raw.phase) ||
      !["processing", "completed", "failed", "cancelled"].includes(raw.state) ||
      !Number.isInteger(raw.progress_percent) || raw.progress_percent < 0 || raw.progress_percent > 100 ||
      raw.progress_basis !== "completed_work_units_not_elapsed_time") throw new Error("Progress belongs to another request or has an invalid value.");
  const countersValid = Number.isSafeInteger(raw.completed_units) && raw.completed_units >= 0 &&
    Number.isSafeInteger(raw.total_units) && raw.total_units > 0 && raw.completed_units <= raw.total_units;
  return { request_id: requestId, video_id: videoId, phase: raw.phase, state: raw.state, progress_percent: raw.progress_percent,
    completed_units: countersValid ? raw.completed_units : null, total_units: countersValid ? raw.total_units : null };
}

export function exportMetadata(raw, videoId, kind) {
  if (!MIME[kind] || raw?.format !== "CORE_DRAFT_PROCEDURE_EXPORT_V1" ||
      raw.video_id !== videoId || raw.document_format !== kind || !UUID.test(raw.export_id) ||
      typeof raw.filename !== "string" || /[\\/\r\n]/.test(raw.filename) ||
      !raw.filename.endsWith(`.${kind}`) || typeof raw.download_url !== "string") throw new Error("Invalid export response.");
  const base = new URL(API_BASE_URL || window.location.origin);
  const url = new URL(raw.download_url, base);
  if (url.origin !== base.origin || url.username || url.password || url.search || url.hash ||
      url.pathname !== `/api/recognition/draft-exports/${raw.export_id}/download/${kind}`) throw new Error("Invalid download URL.");
  return { filename: raw.filename, download_url: url.href, kind };
}

export async function exportDraft(videoId, kind, signal, requestId) {
  if (!MIME[kind]) throw new Error("Unsupported document format.");
  if (requestId != null && !UUID.test(requestId)) throw new Error("Invalid export request identity.");
  const raw = await request("/recognition/export-draft-procedure", {
    method: "POST", body: JSON.stringify({ ...bodyFor(videoId), format: kind }), signal, timeout: 6000000,
    ...(requestId ? { headers: { "X-Draft-Request-ID": requestId } } : {}),
  });
  return exportMetadata(raw, videoId, kind);
}

export async function downloadDraft(metadata, signal) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  const timer = setTimeout(abort, 120000);
  if (signal?.aborted) abort();
  signal?.addEventListener("abort", abort, { once: true });
  try {
    const response = await fetch(metadata.download_url, { signal: controller.signal });
    if (!response.ok) throw new ApiError("Download failed", response.status);
    const blob = await response.blob();
    if (!blob.size || blob.type.split(";")[0] !== MIME[metadata.kind]) throw new Error("Invalid document response.");
    if (signal?.aborted) throw new DOMException("Request cancelled", "AbortError");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    try {
      link.href = url; link.download = metadata.filename;
      document.body.appendChild(link); link.click();
    } finally {
      link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  } finally {
    clearTimeout(timer); signal?.removeEventListener("abort", abort);
  }
}
