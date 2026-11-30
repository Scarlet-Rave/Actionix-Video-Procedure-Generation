import { useRef, useState } from "react";
import { ErrorMessage, Icon } from "./common";
import DraftCompanyTemplateExport from "./draft_company_template_export";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import ExportProgress from "./export_progress";
import CompactProgress from "./compact_progress";

export default function DraftExportOptions() {
  const { draft, file, busy, status, exports, companyExport, workflowDisabled, download, exportProgress } = useAutomatedWorkflow();
  // Restore a previously configured workflow without hiding its saved selection/result.
  const [expanded, setExpanded] = useState(() => !!(companyExport.templateId || companyExport.metadata || companyExport.error));
  const [opened, setOpened] = useState(expanded);
  const configureButton = useRef(null);
  if (!draft) return null;
  const enabled = status?.enabled === true;
  const companyBusy = ["template_upload", "company_export", "company_download"].includes(busy);
  function configure() { setOpened(true); setExpanded((value) => !value); }
  return <section className="draft-export-card" aria-labelledby="draft-download-heading">
    <h2 id="draft-download-heading">Export Procedure</h2>
    <p className="quiet-note">Download the generated draft in a standard format or apply your company template.</p>
    <p className="export-generation-note"><Icon name="info" size={14} />Each new export generates a fresh draft; wording may differ from this preview. Download retries reuse the existing file.</p>
    <div className="export-options">
      {["docx", "pdf"].map((kind) => <div className="export-option" role="group" aria-label={`${kind.toUpperCase()} export`} key={kind}>
        <div className="export-option-heading"><span className={`export-file-icon ${kind === "pdf" ? "pdf" : ""}`}><Icon name="document" size={23} /></span>
        <div className="export-option-copy">
          <h3>Standard {kind.toUpperCase()}</h3>
          <p>{kind === "docx" ? "Editable Word document." : "Ready-to-view document."}</p>
        </div></div>
        <div className="export-option-feedback fixed-card-body" role="region" aria-label={`${kind.toUpperCase()} export status`} tabIndex={busy === kind || exports[kind].error ? 0 : undefined}>
          {busy === kind && <ExportProgress kind={kind} progress={exportProgress} downloading={exports[kind].phase === "download"} />}
          {exports[kind].phase === "ready" && <p className="quiet-note" role="status">{kind.toUpperCase()} download started.</p>}
          {exports[kind].phase === "available" && exports[kind].metadata && <p className="quiet-note" role="status">Document ready</p>}
          {exports[kind].error && <ErrorMessage onRetry={workflowDisabled || file ? undefined : () => download(kind)}>
            {exports[kind].error.length > 120 ? <details><summary>Export failed · Details</summary><p>{exports[kind].error}</p></details> : exports[kind].error}
          </ErrorMessage>}
        </div>
        <button className="button secondary" disabled={workflowDisabled || !!file || (!enabled && !exports[kind].metadata)} onClick={() => download(kind)}><Icon name="download" size={16} />Download {kind.toUpperCase()}</button>
      </div>)}
      <div className={`export-option ${expanded ? "export-option-selected" : ""}`} role="group" aria-label="Company Template DOCX export">
        <div className="export-option-heading"><span className="export-file-icon company"><Icon name="document" size={23} /></span>
        <div className="export-option-copy">
          <h3>Company Template DOCX</h3>
          <p>Fill your own Word template’s placeholders.</p>
        </div></div>
        <div className="export-option-feedback fixed-card-body" role="region" aria-label="Company export status" tabIndex={companyBusy && !expanded ? 0 : undefined}>
          {companyBusy ? (expanded ? <p className="quiet-note" role="status">{{
            template_upload: "Checking template…", company_export: "Generating company DOCX…", company_download: "Downloading company DOCX…",
          }[busy]}</p> : busy === "template_upload" ? <CompactProgress label="Checking template" status="Uploading and validating company template…" /> :
            <ExportProgress kind="company" compact progress={exportProgress} downloading={busy === "company_download"} />) : companyExport.error ?
            <p className="quiet-note">Needs attention · Open configuration</p> : companyExport.metadata ?
            <p className="export-option-status"><Icon name="check" size={14} />Ready to download</p> : companyExport.templateId ?
            <p className="quiet-note">Template selected</p> : null}
        </div>
        <button ref={configureButton} type="button" className="button secondary" aria-label="Configure company template" aria-expanded={expanded} aria-controls="company-template-configuration" onClick={configure}>
          {expanded ? "Hide configuration" : "Configure"}<Icon name={expanded ? "up" : "arrow"} size={16} />
        </button>
        {/* Keep the mounted form when collapsed so selected files and requests are retained. */}
        <div id="company-template-configuration" className="company-template-inline" hidden={!expanded}>
          {opened && <DraftCompanyTemplateExport onCollapse={() => { setExpanded(false); configureButton.current?.focus(); }} />}
        </div>
      </div>
    </div>
  </section>;
}
