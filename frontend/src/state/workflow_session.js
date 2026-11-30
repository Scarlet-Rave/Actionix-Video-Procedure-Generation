import { exportMetadata, previewDraft } from "../api/recognition";
import { draftTemplateMetadata } from "../api/templates";

export const WORKFLOW_SESSION_KEY = "fyp_automated_workflow_v1";
export const WORKFLOW_FORMAT = "FYP_AUTOMATED_WORKFLOW_SESSION_V1";
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const operations = ["", "upload", "generate", "save", "docx", "pdf", "template_upload", "company_export", "company_download"];
export const emptyCompanyExport = () => ({ templateId: "", metadata: null, phase: "idle", error: "" });
export const emptyExports = () => ({ docx: {}, pdf: {} });
export const emptyConversation = () => ({ question: "", messages: [], error: "", failed: null });
export const emptyWorkflow = () => ({ savedDraft: null, video: null, draft: null, busy: "", uploadError: "", generationError: "",
  generationState: "idle", exports: emptyExports(), selectedStep: null, previewVersion: 0, assistantSource: "all",
  uploadedAt: null, generatedAt: null, restoredNote: "", interruptedOperation: "", companyExport: emptyCompanyExport() });

export function safeVideo(value) {
  if (!value || !UUID.test(value.id) || typeof value.filename !== "string" || !value.filename.trim() ||
      value.filename.length > 255 || /[\\/\x00]/.test(value.filename) ||
      (value.duration != null && (!Number.isFinite(value.duration) || value.duration <= 0))) throw new Error("Invalid video metadata");
  return { id: value.id, filename: value.filename, duration: value.duration ?? null };
}
function safeDraft(value, video) {
  if (!Array.isArray(value?.steps) || value.steps.length > 10000) throw new Error("Invalid preview");
  for (const row of value.steps) {
    if ([row.english, row.malay].some((text) => typeof text !== "string" || text.length > 600) ||
        row.target?.length > 512 || row.tool?.length > 255 || row.precaution?.length > 600 ||
        (video.duration != null && row.end > video.duration + .001)) throw new Error("Invalid preview fields");
  }
  return previewDraft({ format: "CORE_DRAFT_PROCEDURE_V1", video: { video_id: video.id }, steps: value.steps }, video.id);
}
function safeExport(value, video, kind) {
  if (!value?.metadata) return {};
  const metadata = value.metadata;
  const url = new URL(metadata.download_url, window.location.origin);
  return { metadata: exportMetadata({ format: "CORE_DRAFT_PROCEDURE_EXPORT_V1", video_id: video.id,
    export_id: url.pathname.split("/")[4], document_format: kind, filename: metadata.filename, download_url: metadata.download_url }, video.id, kind),
    phase: "available" };
}
const safeDate = (value) => typeof value === "string" && Number.isFinite(Date.parse(value)) ? value : null;
function safeCompany(value, video, draft) {
  if (!value || !draft || !video) return emptyCompanyExport();
  if (value.templateId && !UUID.test(value.templateId)) throw new Error("Invalid template identity");
  let metadata = null;
  if (value.metadata) metadata = draftTemplateMetadata({ ...value.metadata, format: "CORE_DRAFT_TEMPLATE_EXPORT_V1",
    review_status: "draft", human_review_required: true, draft_regenerated: true }, video.id, value.templateId);
  return { ...emptyCompanyExport(), templateId: value.templateId || "", metadata, phase: metadata ? "available" : "idle" };
}

function safeSavedDraft(value) {
  if (!value || !["saving", "saved", "failed", "deleted"].includes(value.status)) return null;
  const receipt = UUID.test(value.receipt) ? value.receipt : null;
  const procedureId = value.status === "saved" && receipt && value.procedureId === receipt ? receipt : null;
  if (value.status === "saved" && !procedureId) return null;
  return { status: value.status, receipt, procedureId };
}

// Never serialize an upload response, File object, or the whole React state.
export function workflowSnapshot(state) {
  const video = state.video ? safeVideo(state.video) : null;
  const draft = state.draft && video ? safeDraft(state.draft, video) : null;
  const exports = emptyExports();
  if (draft) for (const kind of ["docx", "pdf"]) exports[kind] = safeExport(state.exports[kind], video, kind);
  return { format: WORKFLOW_FORMAT, video, draft, exports, savedDraft: draft ? safeSavedDraft(state.savedDraft) : null, companyExport: safeCompany(state.companyExport, video, draft), busy: operations.includes(state.busy) ? state.busy : "",
    generationState: ["idle", "processing", "generated", "failed", "interrupted"].includes(state.generationState) ? state.generationState : "idle",
    selectedStep: draft?.steps.some((row) => row.step === state.selectedStep) ? state.selectedStep : null,
    previewVersion: Number.isSafeInteger(state.previewVersion) && state.previewVersion >= 0 ? state.previewVersion : 0,
    interruptedOperation: operations.includes(state.interruptedOperation) ? state.interruptedOperation : "",
    assistantSource: state.assistantSource === "draft" || UUID.test(state.assistantSource) ? state.assistantSource : "all",
    uploadedAt: safeDate(state.uploadedAt), generatedAt: safeDate(state.generatedAt) };
}
export function restoreWorkflow(storage) {
  try {
    storage = storage ?? window.sessionStorage;
    const text = storage.getItem(WORKFLOW_SESSION_KEY);
    if (!text) return emptyWorkflow();
    if (text.length > 2000000) throw new Error("Oversized session");
    const raw = JSON.parse(text);
    if (raw?.format !== WORKFLOW_FORMAT || !operations.includes(raw.busy)) throw new Error("Unsupported session");
    if (raw.draft && !raw.video) throw new Error("Orphaned draft");
    const snapshot = workflowSnapshot(raw);
    const interrupted = snapshot.busy || snapshot.interruptedOperation ||
      (["processing", "interrupted"].includes(snapshot.generationState) ? "generate" : "");
    return { ...emptyWorkflow(), ...snapshot, busy: "",
      savedDraft: snapshot.savedDraft?.status === "saving" ? { ...snapshot.savedDraft, status: "failed" } : snapshot.savedDraft,
      interruptedOperation: interrupted,
      generationState: raw.busy === "generate" || snapshot.generationState === "processing" ? "interrupted" : snapshot.generationState,
      generationError: snapshot.generationState === "failed"
        ? (snapshot.draft ? "The previous generation request failed. Your saved procedure is still available."
          : "The previous generation request failed. You can try again manually.") : "",
      restoredNote: interrupted ? "A previous request was interrupted. Your last saved preview is preserved. Check service status before retrying; nothing was resubmitted." : "" };
  } catch {
    return { ...emptyWorkflow(), restoredNote: "The temporary workflow could not be restored safely. Please upload a video again." };
  }
}
export function persistWorkflow(state, storage) {
  storage = storage ?? window.sessionStorage;
  if (!state.video && !state.busy) { storage.removeItem(WORKFLOW_SESSION_KEY); return; }
  const text = JSON.stringify(workflowSnapshot(state));
  if (text.length > 2000000) throw new Error("Session too large");
  storage.setItem(WORKFLOW_SESSION_KEY, text);
}
