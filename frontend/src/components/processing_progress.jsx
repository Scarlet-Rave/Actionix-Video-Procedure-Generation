import { Link } from "react-router-dom";
import { stages } from "../utils/format";
import { StatusBadge, Icon, ErrorMessage } from "./common";
import PipelineBadge from "./pipeline_badge";
import CompactProgress from "./compact_progress";
export default function ProcessingProgress({ job, onResume, resuming = false }) {
  const progress = Math.max(
    0,
    Math.min(100, Number(job.progress_percent) || 0),
  );
  return (
    <section
      className="card processing-card"
      aria-labelledby="processing-heading"
    >
      <div className="section-heading">
        <div>
          <span className="eyebrow">03 / PROCESSING PROGRESS</span>
          <h2 id="processing-heading">Processing your video</h2>
        </div>
        <StatusBadge status={job.status} />
      </div>
      <PipelineBadge generation={job.pipeline_generation} mode={job.pipeline_mode} />
      {job.status === "completed" ? <p role="status">Your draft is ready for review</p> :
        job.status === "failed" ? <p className="quiet-note">Processing stopped at {Math.floor(progress)}%</p> :
        <CompactProgress label="Processing video" ariaLabel="Video analysis progress" operationId={job.id}
          percentage={progress} status={job.status === "queued" ? "Waiting for the local processor" :
            job.progress_detail || stages[job.current_stage] || "Preparing video analysis"} />}
      {resuming && <CompactProgress label="Resuming saved work" status="Requesting recovery of the existing job…" />}
      {job.status === "failed" && (
        <ErrorMessage>
          {job.error_message ||
            "Video processing could not be completed. The existing evidence has been retained."}
        </ErrorMessage>
      )}
      {job.status === "failed" && onResume && (
        <button className="button secondary" onClick={onResume} disabled={resuming}>
          {resuming ? "Resuming..." : "Resume saved work"}
        </button>
      )}
      {job.status === "completed" &&
        (job.procedure_id ? (
          <Link
            className="button primary"
            to={`/procedures/${job.procedure_id}`}
          >
            Review Generated Procedure
            <Icon name="arrow" size={16} />
          </Link>
        ) : (
          <p>
            The job is complete, but a procedure link is unavailable. Check the
            Procedures page.
          </p>
        ))}
      <small className="record-id">Job ID: {job.id}</small>
    </section>
  );
}
