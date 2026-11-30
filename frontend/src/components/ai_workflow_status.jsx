import CompactProgress from "./compact_progress";
import { Icon } from "./common";
export function GenerationProgress({ progress }) {
  const percent = Number.isInteger(progress?.progress_percent) ? Math.min(99, Math.max(0, progress.progress_percent)) : 0;
  const activity = { preparing: "Preparing video…", recognition: "Recognizing actions…", organizing: "Organizing procedure…",
    language: "Generating bilingual instructions…", preview: "Preparing preview…", completed: "Preparing preview…",
    failed: "Procedure generation could not be completed.", cancelled: "Generation stopped." }[progress?.phase] || "Preparing video…";
  return <div className="generation-progress-panel"><CompactProgress label="Generating procedure" status={activity} percentage={percent}
    operationId={progress?.request_id} ariaLabel="Procedure generation progress"
    state={progress?.state === "failed" ? "error" : progress?.state === "cancelled" ? "cancelled" : "processing"} />
    {progress?.total_windows > 0 && <p className="quiet-note">{progress.completed_windows} of {progress.total_windows} recognition windows complete</p>}
    {progress?.state === "processing" && <ol className="generation-stages" aria-label="Generation stages">
      {["preparing", "recognition", "organizing", "language", "preview"].map((phase, index, phases) => {
        const current = phases.indexOf(progress.phase);
        return <li key={phase} className={index < current ? "complete" : index === current ? "current" : ""}
          aria-current={index === current ? "step" : undefined}>
          <Icon name={index < current ? "check" : index === current ? "refresh" : "circle"} size={15} />
          {["Prepare", "Recognise", "Organise", "Write", "Validate"][index]}
        </li>;
      })}
    </ol>}
  </div>;
}
