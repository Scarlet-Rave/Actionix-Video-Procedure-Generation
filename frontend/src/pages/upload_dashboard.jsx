import { Link, useSearchParams } from "react-router-dom";
import AutomatedUploadDashboard from "./automated_upload_dashboard";
import LegacyUploadDashboard from "./legacy_upload_dashboard";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import { Icon, LoadingState } from "../components/common";
import { GenerationProgress } from "../components/ai_workflow_status";
import ExportProgress from "../components/export_progress";

export default function UploadDashboard() {
  const [params] = useSearchParams();
  const { video, busy, assistantBusy, generationProgress, exportProgress, exports } = useAutomatedWorkflow();
  let savedJob = false;
  try { savedJob = Boolean(JSON.parse(sessionStorage.getItem("fyp_upload") || "{}").jobId); }
  catch { /* Optional legacy session restoration. */ }
  const legacy = params.has("job") || params.get("workflow") === "jobs" ||
    (savedJob && !video && !busy && params.get("workflow") !== "preview");
  return legacy ? <>
    <p className="legacy-back"><Link className="text-link" to="/?workflow=preview"><Icon name="arrow" className="point-back" size={16} />Open automated draft preview</Link></p>
    {busy || assistantBusy ? <section className="card">
      {busy === "generate" ? <GenerationProgress progress={generationProgress} /> :
        ["docx","pdf","company_export","company_download"].includes(busy) ?
          <ExportProgress kind={busy.startsWith("company") ? "company" : busy} progress={exportProgress}
            downloading={busy === "company_download" || exports[busy]?.phase === "download"} /> :
          <LoadingState label="The current AI workflow is still running. Saved-job controls will be available when it finishes." />}
    </section> : <LegacyUploadDashboard />}
  </> : <AutomatedUploadDashboard />;
}
