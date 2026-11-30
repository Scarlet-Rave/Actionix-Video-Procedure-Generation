import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "../api/client";
import { uploadVideo } from "../api/videos";
import { getProcedure, saveGeneratedDraft } from "../api/procedures";
import { recognitionStatus, recognitionMessage, generateDraft, exportDraft, downloadDraft } from "../api/recognition";
import { draftAssistantContext, releaseAssistant } from "../api/assistant";
import { uploadTemplate, exportDraftTemplate, companyTemplateMessage } from "../api/templates";
import { pollDraftProgress } from "../utils/draft_progress";
import { WORKFLOW_SESSION_KEY, emptyConversation, emptyExports, emptyCompanyExport, emptyWorkflow, persistWorkflow, restoreWorkflow, safeVideo } from "./workflow_session";

const AutomatedWorkflowContext = createContext(null);
export function useAutomatedWorkflow() {
  const value = useContext(AutomatedWorkflowContext);
  if (!value) throw new Error("AutomatedWorkflowProvider is required");
  return value;
}
export function AutomatedWorkflowProvider({ children }) {
  const [state, setState] = useState(() => restoreWorkflow());
  const [file, setFile] = useState(null), [status, setStatus] = useState(null), [statusError, setStatusError] = useState("");
  const [draftChat, setDraftChat] = useState(emptyConversation), [assistantBusy, setAssistantBusy] = useState(false);
  const [persistenceError, setPersistenceError] = useState("");
  const [generationProgress, setGenerationProgress] = useState(null);
  const [exportProgress, setExportProgress] = useState(null);
  const active = useRef(null), mounted = useRef(false), statusRequest = useRef(null), assistantActive = useRef(false);
  const { video, draft, busy, exports } = state;
  // Synchronous ownership guard also covers stale callbacks before React commits the upload result.
  const uploadedVideoId = useRef(video?.id || null);
  const generatedVideoId = useRef(draft?.steps?.length ? uploadedVideoId.current : null);
  const update = useCallback((patch) => setState((current) => ({ ...current, ...patch })), []);
  const assistantContext = useMemo(() => draft && video ? draftAssistantContext(draft, video) : null, [draft, video]);
  const handleAssistantBusy = useCallback((value) => {
    assistantActive.current = value;
    if (mounted.current) setAssistantBusy(value);
  }, []);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; statusRequest.current?.abort(); active.current?.abort(); };
  }, []);
  useEffect(() => {
    try { persistWorkflow(state); setPersistenceError(""); }
    catch {
      try { sessionStorage.removeItem(WORKFLOW_SESSION_KEY); } catch { /* storage may be disabled */ }
      setPersistenceError("This browser could not save the temporary preview for reload. In-app navigation still keeps your current workflow.");
    }
  }, [state]);
  function markProceduresDeleted(ids) {
    setState((current) => {
      const saved = current.savedDraft;
      const removed = saved?.receipt && ids.includes(saved.receipt);
      return { ...current, savedDraft: removed ? { status: "deleted", receipt: null, procedureId: null } : saved,
        assistantSource: ids.includes(current.assistantSource) ? "all" : current.assistantSource };
    });
  }
  const savedId = state.savedDraft?.procedureId;
  useEffect(() => {
    if (!savedId) return;
    const controller = new AbortController();
    getProcedure(savedId, controller.signal).catch((error) => {
      if (!controller.signal.aborted && error.status === 404) markProceduresDeleted([savedId]);
    });
    return () => controller.abort();
  }, [savedId]);

  async function checkStatus() {
    statusRequest.current?.abort(); const controller = new AbortController(); statusRequest.current = controller;
    setStatus(null); setStatusError("");
    try {
      const current = await recognitionStatus(controller.signal);
      if (!controller.signal.aborted && mounted.current) setStatus(current);
    } catch (error) {
      if (!controller.signal.aborted && mounted.current) setStatusError(recognitionMessage(error, "status"));
    }
  }
  async function run(name, operation) {
    if (active.current || assistantActive.current) return;
    const controller = new AbortController(); active.current = controller;
    update({ busy: name, restoredNote: "", interruptedOperation: "" });
    try { return await operation(controller.signal); }
    finally {
      if (active.current === controller) {
        active.current = null;
        if (mounted.current) update({ busy: "" });
      }
    }
  }
  async function confirmService(signal) {
    const current = await recognitionStatus(signal);
    if (signal.aborted) throw new DOMException("Request cancelled", "AbortError");
    setStatus(current);
    if (current.enabled !== true) throw new ApiError("Service unavailable", 503);
    if (current.busy) throw new ApiError("Service busy", 409);
    await releaseAssistant(signal);
  }
  function resetConversation() { setDraftChat(emptyConversation()); }
  function upload() {
    if (!file || uploadedVideoId.current) return;
    return run("upload", async (signal) => {
      update({ uploadError: "" });
      try {
        const value = await uploadVideo(file, signal);
        if (signal.aborted) return;
        const savedVideo = safeVideo({ id: value.id, filename: value.original_filename || file.name, duration: value.duration_seconds });
        uploadedVideoId.current = savedVideo.id;
        setFile(null); resetConversation();
        setState((current) => ({ ...emptyWorkflow(), video: savedVideo, uploadedAt: new Date().toISOString(),
          busy: "upload", previewVersion: current.previewVersion + 1 }));
      } catch (error) { if (!signal.aborted) update({ uploadError: recognitionMessage(error, "upload") }); }
    });
  }
  async function saveDraft(videoId, receipt, signal) {
    let result;
    try {
      const procedureId = await saveGeneratedDraft(videoId, receipt, signal);
      result = { status: "saved", receipt, procedureId };
    } catch (error) {
      result = error.status === 410 ? { status: "deleted", receipt: null } : { status: "failed", receipt };
    }
    if (signal.aborted) return;
    setState((current) => current.savedDraft?.status === "saving" && current.savedDraft.receipt === receipt
      ? { ...current, savedDraft: result } : current);
  }
  function retrySave() {
    const saved = state.savedDraft;
    if (!mounted.current || uploadedVideoId.current !== video?.id || !draft || saved?.status !== "failed" || !saved.receipt) return;
    return run("save", async (signal) => {
      update({ savedDraft: { ...saved, status: "saving" } });
      await saveDraft(video.id, saved.receipt, signal);
    });
  }
  function generate() {
    if (!mounted.current || !video || uploadedVideoId.current !== video.id ||
        generatedVideoId.current === video.id || file || status?.enabled !== true) return;
    return run("generate", async (signal) => {
      const requestId = crypto.randomUUID();
      setGenerationProgress({ request_id: requestId, video_id: video.id, state: "processing", phase: "preparing", progress_percent: 0 });
      update({ generationError: "", generationState: "processing" });
      let stopProgress;
      try {
        await confirmService(signal);
        stopProgress = pollDraftProgress(video.id, requestId, signal, (next) => {
          if (signal.aborted || active.current?.signal !== signal || !mounted.current) return;
          setGenerationProgress((current) => current?.request_id === requestId ? { ...next,
            progress_percent: Math.max(current.progress_percent, Math.min(99, next.progress_percent)) } : current);
        });
        const value = await generateDraft(video.id, signal, requestId, (next) => {
          if (signal.aborted || active.current?.signal !== signal || !mounted.current) return;
          setGenerationProgress((current) => ({ ...next,
            progress_percent: Math.max(current?.progress_percent || 0, Math.min(99, next.progress_percent)) }));
        });
        if (!signal.aborted) {
          // Commit ownership before releasing the active request or rendering the draft.
          generatedVideoId.current = video.id;
          setGenerationProgress({ request_id: requestId, video_id: video.id, state: "completed", phase: "completed", progress_percent: 100 });
          resetConversation();
          stopProgress?.();
          const receipt = value.saveReceipt;
          setState((current) => ({ ...current, draft: { steps: value.steps },
            busy: receipt ? "save" : current.busy,
            savedDraft: receipt ? { status: "saving", receipt } : receipt === null ? { status: "failed" } : null,
            video: { ...current.video, duration: value.duration_seconds ?? current.video.duration }, exports: emptyExports(), selectedStep: null,
            companyExport: { ...emptyCompanyExport(), templateId: current.companyExport.templateId },
            previewVersion: current.previewVersion + 1, generationState: "generated", generatedAt: new Date().toISOString(), assistantSource: "draft" }));
          if (receipt) await saveDraft(video.id, receipt, signal);
        }
      } catch (error) { if (!signal.aborted) {
        setGenerationProgress((current) => current?.video_id === video.id ? { ...current, state: "failed", phase: "failed" } : current);
        update({ generationError: recognitionMessage(error), generationState: "failed" });
      } } finally { stopProgress?.(); }
    });
  }
  function download(kind) {
    if (!video || !draft || file || !["docx", "pdf"].includes(kind)) return;
    return run(kind, async (signal) => {
      setExportProgress(null);
      let metadata = exports[kind].metadata, phase = metadata ? "download" : kind;
      let stopProgress;
      const setExport = (value) => setState((current) => ({ ...current, exports: { ...current.exports, [kind]: value } }));
      setExport({ metadata, error: "", phase: metadata ? "download" : "export" });
      try {
        if (!metadata) {
          await confirmService(signal);
          const tracking = trackExport(kind, signal); stopProgress = tracking.stop;
          metadata = await exportDraft(video.id, kind, signal, tracking.id);
          if (signal.aborted) return;
          stopProgress();
          setExport({ metadata, phase: "download" });
        }
        phase = "download"; await downloadDraft(metadata, signal);
        if (!signal.aborted) setExport({ metadata, phase: "ready" });
      } catch (error) {
        if (!signal.aborted) setExport({ metadata, error: recognitionMessage(error, phase), phase: "error" });
      } finally { stopProgress?.(); }
    });
  }
  function trackExport(kind, signal) {
    const id = crypto.randomUUID();
    setExportProgress({ request_id: id, video_id: video.id, kind, phase: "preparing", progress_percent: 0 });
    const stop = pollDraftProgress(video.id, id, signal, (next) => {
      if (signal.aborted || active.current?.signal !== signal || !mounted.current) return;
      // One more real work unit remains: the completed, validated document response.
      const percent = next.total_units ? Math.floor(100 * next.completed_units / (next.total_units + 1)) : 0;
      setExportProgress((current) => current?.request_id === id ? { ...current,
        phase: next.state === "completed" ? "document" : next.phase,
        progress_percent: Math.max(current.progress_percent, Math.min(99, percent)) } : current);
    });
    return { id, stop };
  }
  function clearWorkflow() {
    active.current?.abort(); active.current = null;
    uploadedVideoId.current = null;
    generatedVideoId.current = null;
    setGenerationProgress(null);
    setExportProgress(null);
    setFile(null); resetConversation(); setState(emptyWorkflow());
    try { sessionStorage.removeItem(WORKFLOW_SESSION_KEY); } catch { /* state still clears in memory */ }
  }
  function selectCompanyTemplate(templateId) {
    if (active.current || assistantActive.current) return;
    setState((current) => current.draft ? { ...current, companyExport: { ...emptyCompanyExport(), templateId } } : current);
  }
  function uploadCompanyTemplate(file) {
    return run("template_upload", async (signal) => {
      try {
        const result = await uploadTemplate(file, signal);
        if (signal.aborted) return;
        update({ companyExport: { ...emptyCompanyExport(), templateId: result.id } });
        return result;
      } catch (error) { if (!signal.aborted) throw new ApiError(companyTemplateMessage(error, "upload"), error.status); }
    });
  }
  function generateCompanyExport() {
    if (!video || !draft || file || !state.companyExport.templateId || status?.enabled !== true) return;
    return run("company_export", async (signal) => {
      setExportProgress(null);
      const templateId = state.companyExport.templateId;
      update({ companyExport: { ...emptyCompanyExport(), templateId, phase: "exporting" } });
      let stopProgress;
      try {
        await confirmService(signal);
        const tracking = trackExport("company", signal); stopProgress = tracking.stop;
        const metadata = await exportDraftTemplate(video.id, templateId, signal, tracking.id);
        if (!signal.aborted) update({ companyExport: { templateId, metadata, phase: "available", error: "" } });
      } catch (error) { if (!signal.aborted) update({ companyExport: { templateId, metadata: null, phase: "error", error: companyTemplateMessage(error) } }); }
      finally { stopProgress?.(); }
    });
  }
  function downloadCompanyExport() {
    const current = state.companyExport;
    if (!current.metadata) return;
    return run("company_download", async (signal) => {
      update({ companyExport: { ...current, phase: "downloading", error: "" } });
      try {
        await downloadDraft(current.metadata, signal);
        if (!signal.aborted) update({ companyExport: { ...current, phase: "downloaded", error: "" } });
      } catch (error) { if (!signal.aborted) update({ companyExport: { ...current, phase: "download_error", error: companyTemplateMessage(error, "download") } }); }
    });
  }
  const value = { ...state, file, status, statusError, persistenceError, generationProgress, exportProgress, assistantContext, draftChat, setDraftChat,
    assistantBusy, handleAssistantBusy, workflowDisabled: !!busy || assistantBusy,
    setFile: (value) => { if (!uploadedVideoId.current && !active.current && !assistantActive.current) { setFile(value); update({ uploadError: "" }); } },
    setSelectedStep: (step) => update({ selectedStep: step }), setAssistantSource: (source) => update({ assistantSource: source }),
    selectCompanyTemplate, uploadCompanyTemplate, generateCompanyExport, downloadCompanyExport,
    checkStatus, upload, generate, retrySave, markProceduresDeleted, download, clearWorkflow };
  return <AutomatedWorkflowContext.Provider value={value}>{children}</AutomatedWorkflowContext.Provider>;
}
