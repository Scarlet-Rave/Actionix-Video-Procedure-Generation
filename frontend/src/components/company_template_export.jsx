import { useEffect, useRef, useState } from "react";
import { listTemplates, uploadTemplate, generateTemplateExport, templateDownloadUrl } from "../api/templates";
import { Icon, ErrorMessage, LoadingState } from "./common";
import CompactProgress from "./compact_progress";
import ExportProgress from "./export_progress";

const placeholders = ["TITLE", "SUMMARY", "TARGET", "TOOLS", "STEPS", "REVIEW_STATUS", "OBSERVATIONS"];
function uniqueTemplates(rows) {
  const seen = new Set();
  return rows.filter((item) => {
    const key = item.sha256 || item.id;
    if (seen.has(key)) return false;
    seen.add(key); return true;
  });
}
export default function CompanyTemplateExport({ procedureId, disabled = false, draftMode = false, draftState,
  onSelectTemplate, onGenerate, onDownload, onUploadTemplate, generationDisabled = false, exportProgress }) {
  const [templates, setTemplates] = useState([]), [localSelected, setLocalSelected] = useState("");
  const [file, setFile] = useState(null), [busy, setBusy] = useState("");
  const [loading, setLoading] = useState(true), [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0), [localOutput, setLocalOutput] = useState(null);
  const selected = draftMode ? draftState.templateId : localSelected;
  const output = draftMode ? draftState.metadata : localOutput;
  const setSelected = draftMode ? onSelectTemplate : setLocalSelected;
  const setOutput = draftMode ? () => {} : setLocalOutput;
  const [notice, setNotice] = useState("");
  const [failedAction, setFailedAction] = useState("");
  const active = useRef(null);
  useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError("");
    listTemplates(controller.signal).then((rows) => {
      if (!controller.signal.aborted) {
        if (!Array.isArray(rows)) throw new Error("The template list could not be read. Refresh and try again.");
        setTemplates(uniqueTemplates(rows));
      }
    }).catch((err) => { if (!controller.signal.aborted) setError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => () => active.current?.abort(), []);
  const template = templates.find((item) => item.id === selected);
  const blocked = disabled || !!busy;
  async function act(name, operation) {
    if (blocked || active.current) return;
    const controller = new AbortController(); active.current = controller;
    setBusy(name); setError(""); setNotice(""); setFailedAction("");
    try { await operation(controller.signal); }
    catch (err) { if (!controller.signal.aborted) { setError(err.message); setFailedAction(name); } }
    finally { if (!controller.signal.aborted) { setBusy(""); active.current = null; } }
  }
  function upload() {
    if (!file) return;
    act("upload", async (signal) => {
      const value = await (onUploadTemplate ? onUploadTemplate(file) : uploadTemplate(file, signal));
      if (signal.aborted || !value) return;
      setTemplates((rows) => uniqueTemplates([value, ...rows])); setSelected(value.id); setOutput(null);
      if (draftMode) setFile(null);
      if (value.already_uploaded) setNotice("This template has already been uploaded.");
    });
  }
  function generate() {
    if (!template?.compatible) return;
    if (draftMode) { onGenerate(); return; }
    act("generate", async (signal) => {
      setOutput(null);
      const value = await generateTemplateExport(procedureId, selected, signal);
      if (!signal.aborted) setOutput(value);
    });
  }
  const selector = <>
    <label htmlFor="company-template-select">Company template</label>
    <select id="company-template-select" value={selected} disabled={blocked || loading} onChange={(event) => { setSelected(event.target.value); setOutput(null); }}>
      <option value="">{loading ? "Loading templates…" : "Select a template"}</option>
      {templates.map((item) => <option key={item.id} value={item.id}>{item.original_filename}{item.compatible ? "" : " · Needs changes"}</option>)}
    </select>
    {loading && <LoadingState label="Loading company templates…" />}
    {draftMode && !selected && <p className="quiet-note">No company template selected.</p>}
    {draftMode && selected && !template && !loading && !error && <p role="alert">The selected template is no longer available. Choose a registered template.</p>}
  </>;
  return (
    <div className="company-template-panel">
      <hr />
      <h3>{draftMode ? "Company Template DOCX" : "Company template"}</h3>
      <p className="quiet-note">{draftMode ? "Use a registered template or upload a new DOCX template." : "Create a separate company-formatted DOCX. Standard DOCX and PDF exports stay unchanged."}</p>
      {draftMode && selector}
      <div className="template-upload-box">
        <div className="template-upload-heading"><span className="tinted-icon"><Icon name="upload" size={18} /></span>
          <div><label htmlFor="company-template-file">Upload company template</label><p className="quiet-note">DOCX · up to 5 MiB</p></div>
        </div>
      <input id="company-template-file" type="file" accept=".docx" disabled={blocked} onChange={(event) => {
        const next = event.target.files?.[0]; setError("");
        if (!next) { setFile(null); return; }
        if (!next.name.toLowerCase().endsWith(".docx") || next.size > 5 * 1024 * 1024) {
          setFile(null); setError("Choose a .docx file of 5 MiB or smaller."); return;
        }
        setFile(next);
      }} />
      <button className="button secondary full-width" disabled={!file || blocked} onClick={upload}>
        {busy === "upload" ? "Checking template…" : "Upload and check template"}
      </button>
      {draftMode && file && <p className="quiet-note">Upload and check the selected template file before generating a company document.</p>}
      </div>
      {busy === "upload" && <CompactProgress label="Checking company template" status="Uploading and validating company template…" />}
      {notice && <p role="status">{notice}</p>}
      {!draftMode && selector}
      {template && (draftMode ? <div className={`template-compatibility template-compatibility-compact ${template.compatible ? "compatible" : "incompatible"}`}>
        <div className="template-compatibility-row" role="status"><Icon name={template.compatible ? "check" : "close"} size={16} /><strong>{template.compatible ? template.warnings.length ? "Compatible with warnings" : "Compatible" : "Incompatible"}</strong></div>
        {!template.compatible && <p>{template.missing_placeholders.some((key) => ["TITLE", "STEPS"].includes(key)) ? "Required placeholders missing" : "Unsupported template content. Check template details."}</p>}
        <p className="template-detected">Detected placeholders</p><div className="template-placeholder-tags">{template.detected_placeholders.map((key) => <span className="badge" key={key}>{key}</span>)}</div>
        <details className="template-validation-details"><summary>Template details</summary>
          {template.missing_placeholders.length > 0 && <p>Missing: {template.missing_placeholders.join(", ")}</p>}
          {template.unsupported_placeholders.length > 0 && <p>Unsupported: {template.unsupported_placeholders.join(", ")}</p>}
          {[...template.errors, ...template.warnings].length > 0 && <ul>{[...template.errors, ...template.warnings].map((message, i) => <li key={i}>{message}</li>)}</ul>}
        </details>
      </div> : <div className={`template-compatibility ${template.compatible ? "compatible" : "incompatible"}`} role="status">
        <strong>{template.compatible ? "Compatible template" : "Template needs changes"}</strong>
        <p>Detected: {template.detected_placeholders.join(", ") || "None"}</p>
        {template.missing_placeholders.length > 0 && <p>Missing: {template.missing_placeholders.join(", ")}</p>}
        {template.unsupported_placeholders.length > 0 && <p>Unsupported: {template.unsupported_placeholders.join(", ")}</p>}
        {[...template.errors, ...template.warnings].length > 0 && <ul>{[...template.errors, ...template.warnings].map((message, i) => <li key={i}>{message}</li>)}</ul>}
      </div>)}
      <details className="template-guidance"><summary>Supported placeholders</summary>
        <p>Required: TITLE and STEPS. Put STEPS, TOOLS and OBSERVATIONS alone in a paragraph. Use simple paragraphs or unmerged table cells; keep header/footer content static.</p>
        <div>{placeholders.map((name) => <code key={name}>{`{{${name}}}`}</code>)}</div>
        <p>Missing optional sections are appended to preserve recorded content. Macros and password-protected documents are unsupported.</p>
      </details>
      {error && <div className="template-error" role="alert"><p>{error}</p><button className="button small secondary" disabled={blocked} onClick={() => setAttempt((n) => n + 1)}>Reload templates</button>
        {draftMode && failedAction === "upload" && <button className="button small secondary" disabled={blocked || !file} onClick={upload}>Retry template upload</button>}
      </div>}
      {draftMode && <p className="company-export-notice"><Icon name="info" size={14} /><span>Company export regenerates the draft before applying the template. Wording may differ from this preview. Download retries reuse the completed file.</span></p>}
      <button className="button secondary full-width" disabled={!template?.compatible || blocked || loading || generationDisabled || (draftMode && !!file)} onClick={generate}>
        <Icon name="document" size={16} />{busy === "generate" || draftState?.phase === "exporting" ? "Generating company DOCX…" : "Generate company DOCX"}
      </button>
      {draftMode && draftState.phase === "exporting" && <ExportProgress kind="company" progress={exportProgress} />}
      {!draftMode && busy === "generate" && <CompactProgress label="Generating company DOCX" status="Applying template and validating document…" />}
      {draftMode && draftState.error && <ErrorMessage onRetry={blocked ? undefined : draftState.phase === "download_error" ? onDownload : generationDisabled || !!file || !template?.compatible ? undefined : onGenerate}>{draftState.error}</ErrorMessage>}
      {draftMode && output ? <div className="company-export-result"><p className="company-document-ready"><Icon name="check" size={15} />Document ready</p><p className="quiet-note">{template?.original_filename || "Company DOCX"} · {output.step_count} steps</p>
        <button type="button" className="button secondary" disabled={blocked} onClick={onDownload}><Icon name="download" size={16} />Download company DOCX</button>
        <details className="company-output-details"><summary>Export details</summary><p className="quiet-note">{output.filename}</p><p className="quiet-note">Draft · Human review required</p></details>
        {draftState.phase === "downloading" && <ExportProgress kind="company" downloading />}
        {draftState.phase === "downloaded" && <p role="status">Company DOCX download started.</p>}
      </div> : output && <a className="button secondary full-width" href={templateDownloadUrl(procedureId, output.export_id)}><Icon name="download" size={16} />Download company DOCX</a>}
      <p className="quiet-note">Company PDF conversion is not available in V1. Use the standard PDF export above.</p>
    </div>
  );
}
