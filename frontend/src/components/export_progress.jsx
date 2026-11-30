import CompactProgress from "./compact_progress";

export default function ExportProgress({ kind, progress, downloading = false, compact = false }) {
  const matching = progress?.kind === kind ? progress : null;
  const name = kind === "company" ? "company DOCX" : kind.toUpperCase();
  const status = downloading ? `Downloading ${name}…` : {
    preparing: "Preparing a fresh draft…", recognition: "Recognizing actions…",
    organizing: "Organizing procedure…", language: "Generating bilingual content…",
    preview: "Validating draft…", document: kind === "company"
      ? (compact ? "Applying template and preparing DOCX…" : "Applying company template and preparing document…")
      : `Creating and validating ${name}…`,
  }[matching?.phase] || "Preparing a fresh draft…";
  return <CompactProgress key={downloading ? "download" : matching?.request_id || kind}
    label={downloading ? `Downloading ${name}` : `Generating ${name}`} status={status}
    percentage={downloading ? 0 : matching?.progress_percent || 0} operationId={matching?.request_id}
    ariaLabel={`${name} ${downloading ? "download" : "export"} progress`} />;
}
