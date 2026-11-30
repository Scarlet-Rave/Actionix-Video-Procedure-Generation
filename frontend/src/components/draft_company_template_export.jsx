import CompanyTemplateExport from "./company_template_export";
import { useAutomatedWorkflow } from "../state/automated_workflow";

export default function DraftCompanyTemplateExport({ onCollapse }) {
  const workflow = useAutomatedWorkflow();
  if (!workflow.draft) return null;
  return <section className="draft-company-template" aria-label="Company Template Export">
    <div className="company-config-header"><span className="badge status-draft">Draft · Human review required</span>
      <button type="button" className="button small secondary" aria-label="Collapse company template configuration" onClick={onCollapse}>Collapse</button></div>
      <CompanyTemplateExport draftMode draftState={workflow.companyExport} exportProgress={workflow.exportProgress}
        disabled={workflow.workflowDisabled || !!workflow.file}
        generationDisabled={workflow.status?.enabled !== true}
        onSelectTemplate={workflow.selectCompanyTemplate} onUploadTemplate={workflow.uploadCompanyTemplate}
        onGenerate={workflow.generateCompanyExport} onDownload={workflow.downloadCompanyExport} />
  </section>;
}
