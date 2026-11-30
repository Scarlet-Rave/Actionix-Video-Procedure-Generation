import { timeRange } from "../utils/format";
export default function EvidencePanel({ step }) {
  return (
    <details className="evidence-panel">
      <summary>
        View AI Evidence <span>Read-only</span>
      </summary>
      <div className="evidence-body">
        <dl>
          <div>
            <dt>Observed time range</dt>
            <dd>{timeRange(step.start_time, step.end_time)}</dd>
          </div>
          <div>
            <dt>Evidence summary</dt>
            <dd>{step.evidence_summary || "No summary recorded."}</dd>
          </div>
          <div>
            <dt>Uncertainty</dt>
            <dd>
              {step.uncertainty ||
                "No uncertainty recorded; this does not establish ground truth."}
            </dd>
          </div>
          {step.evidence_periods?.length > 1 && (
            <div>
              <dt>Observed periods</dt>
              <dd>
                {step.evidence_periods.map((period, index) => (
                  <span className="period" key={index}>
                    {timeRange(period.start_time, period.end_time)}
                  </span>
                ))}
              </dd>
            </div>
          )}
          {Object.entries(step.source_references || {}).map(([key, value]) => (
            <div key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>{Array.isArray(value) ? value.join(", ") : String(value)}</dd>
            </div>
          ))}
          {step.semantic_consistency && (
            <>
              <div>
                <dt>Semantic consistency</dt>
                <dd>{step.semantic_consistency.status.replaceAll("_", " ")}</dd>
              </div>
              <div>
                <dt>Consistency review note</dt>
                <dd>{step.semantic_consistency.note}</dd>
              </div>
              {step.semantic_consistency.upstream_interpretations?.map((source) => (
                <div key={source.segment_id}>
                  <dt>Upstream visual action · {source.segment_id}</dt>
                  <dd>
                    {Object.entries(source.interpretation || {}).map(([key, value]) => (
                      <p key={key}>{key.replaceAll("_", " ")}: {value || "Not recorded"}</p>
                    ))}
                  </dd>
                </div>
              ))}
              <div>
                <dt>Upstream action tags</dt>
                <dd>{step.semantic_consistency.upstream_action_tags?.join(", ") || "Not available"}</dd>
              </div>
              <div>
                <dt>Current procedure action</dt>
                <dd>{step.action || "Not specified"}</dd>
              </div>
              <div>
                <dt>Procedure action tags</dt>
                <dd>{step.semantic_consistency.procedure_action_tags?.join(", ") || "Not available"}</dd>
              </div>
            </>
          )}
        </dl>
        <p className="quiet-note">
          These machine observations stay attached to the step when wording or
          order changes.
        </p>
      </div>
    </details>
  );
}
