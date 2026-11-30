export function pipelineVerified(status) {
  return status?.backend === "ok" && status.database === "ok" &&
    status.pipeline_identity_verified === true &&
    typeof status.active_pipeline === "string" && status.active_pipeline.trim().length > 0;
}

export default function PipelineBadge({ generation, mode, active = false }) {
  const known = typeof generation === "string" && generation.trim().length > 0;
  return (
    <span className={`pipeline-badge${known ? "" : " unknown"}`}>
      {active ? "Active Pipeline: " : "Pipeline: "}
      {known ? `${mode === "development" ? "Development • " : ""}${generation}` : "Unknown"}
    </span>
  );
}
