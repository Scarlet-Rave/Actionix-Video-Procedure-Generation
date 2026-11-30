import { request, API_BASE_URL } from "./client";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
export function draftTemplateMetadata(raw, videoId, templateId) {
  if (raw?.format !== "CORE_DRAFT_TEMPLATE_EXPORT_V1" || raw.video_id !== videoId || raw.template_id !== templateId ||
      !UUID.test(videoId) || !UUID.test(templateId) || !UUID.test(raw.export_id) || raw.review_status !== "draft" ||
      raw.human_review_required !== true || raw.draft_regenerated !== true || !Number.isSafeInteger(raw.step_count) || raw.step_count < 1 ||
      raw.filename !== `company_draft_${videoId}_${raw.export_id}.docx` || typeof raw.download_url !== "string") throw new Error("Invalid company export response.");
  const base = new URL(API_BASE_URL || window.location.origin), url = new URL(raw.download_url, base);
  if (url.origin !== base.origin || url.username || url.password || url.search || url.hash ||
      url.pathname !== `/api/recognition/draft-template-exports/${raw.export_id}/download/docx`) throw new Error("Invalid company download URL.");
  return { export_id: raw.export_id, video_id: videoId, template_id: templateId, filename: raw.filename,
    download_url: url.href, step_count: raw.step_count, kind: "docx" };
}
export async function exportDraftTemplate(videoId, templateId, signal, requestId) {
  if (!UUID.test(videoId) || !UUID.test(templateId)) throw new Error("Choose an uploaded video and registered template.");
  if (requestId != null && !UUID.test(requestId)) throw new Error("Invalid export request identity.");
  const raw = await request("/recognition/template-export-draft-procedure", { method: "POST",
    body: JSON.stringify({ video_id: videoId, stride_seconds: 1, language: "bilingual", template_id: templateId }), signal, timeout: 6000000,
    ...(requestId ? { headers: { "X-Draft-Request-ID": requestId } } : {}) });
  return draftTemplateMetadata(raw, videoId, templateId);
}
export function companyTemplateMessage(error, operation = "generate") {
  if (error?.assistantRelease) return "The AI Assistant is still releasing memory. Wait a moment and try again.";
  if (error?.status === 409) return "The company export is busy or failed an integrity check. Check the current state before retrying.";
  if (error?.status === 404) return "The video, template or completed company export is no longer available.";
  if (error?.status === 422) return "This template or draft is not compatible with automated procedure export. Check the compatibility report.";
  if (error?.status === 504) return "Company document generation timed out. Check backend status before retrying.";
  return operation === "download" ? "Company document download failed. Try downloading the existing file again." :
    operation === "upload" ? "Template upload failed. Choose a compatible .docx file of 5 MiB or smaller and retry." :
    "Company document generation failed. Your temporary draft has not changed. Retry manually when ready.";
}

export const listTemplates = (signal) => request("/templates", { signal });
export function uploadTemplate(file, signal) {
  const body = new FormData(); body.append("file", file);
  return request("/templates", { method: "POST", body, signal });
}
export const generateTemplateExport = (procedureId, templateId, signal) =>
  request(`/procedures/${encodeURIComponent(procedureId)}/template-exports`, {
    method: "POST", body: JSON.stringify({ template_id: templateId }), signal, timeout: 180000,
  });
export const templateDownloadUrl = (procedureId, exportId) =>
  `${API_BASE_URL}/api/procedures/${encodeURIComponent(procedureId)}/template-exports/${encodeURIComponent(exportId)}/download/docx`;
