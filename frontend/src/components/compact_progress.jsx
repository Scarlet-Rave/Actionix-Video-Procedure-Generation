import { useRef } from "react";

// Pending-only requests have zero confirmed completed units out of one.
// No timer, expected duration, byte estimate, or model token estimate is used.
export default function CompactProgress({ label = "Working", status = "Waiting for the response…",
  percentage = 0, operationId = label, state = "processing", ariaLabel, className = "" }) {
  const highwater = useRef({ id: operationId, value: 0 });
  if (highwater.current.id !== operationId) highwater.current = { id: operationId, value: 0 };
  const value = Number.isFinite(percentage) ? Math.max(0, Math.min(99, Math.floor(percentage))) : 0;
  highwater.current.value = Math.max(highwater.current.value, value);
  if (state === "success") return <p className="quiet-note" role="status">{status}</p>;
  if (state === "error" || state === "cancelled") return <p className="quiet-note" role="alert">{status}</p>;
  const percent = highwater.current.value;
  return <div className={`compact-progress generation-progress ${className}`} data-progress-basis="confirmed-work-only">
    <div className="compact-progress-label generation-progress-label"><strong>{label}</strong><span>{percent}%</span></div>
    <div className="compact-progress-track generation-progress-track" role="progressbar"
      aria-label={ariaLabel || `${label} progress`} aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={percent} aria-valuetext={`${percent}% of confirmed work completed`}>
      <span style={{ width: `${percent}%` }} />
    </div>
    <p className="quiet-note" role="status">{status}</p>
  </div>;
}
