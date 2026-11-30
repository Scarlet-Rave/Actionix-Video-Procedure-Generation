import { Link } from "react-router-dom";
import { documentUrl } from "../api/procedures";
import CompactProgress from "./compact_progress";
export function Icon({ name, size = 20, ...props }) {
  const shapes = {
    library: <><path d="M4 6h2v14H4zm5-3h2v17H9zm5 3 3-1 4 14-3 1z" /></>,
    external: <><path d="M13 5h6v6m0-6-9 9" /><path d="M19 13v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5" /></>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5 9a8 8 0 0 1 13-4l2 3M4 16l2 3a8 8 0 0 0 13-4" /></>,
    offline: <><path d="m3 3 18 18M2 8.8a16 16 0 0 1 4.4-2.5m3.3-.9A16 16 0 0 1 22 9M5 12.8a11 11 0 0 1 4.2-2.2m6.6.2a11 11 0 0 1 3.2 2M8.5 16.2a5 5 0 0 1 5.4-.6M12 20h.01" /></>,
    lock: <><rect x="5" y="10" width="14" height="11" rx="2" /><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2" /></>,
    workflow: <><rect x="3" y="3" width="6" height="6" rx="1" /><rect x="15" y="15" width="6" height="6" rx="1" /><path d="M6 9v7a2 2 0 0 0 2 2h7M9 6h6a3 3 0 0 1 3 3v6" /></>,
    list: <path d="m3 6 2 2 3-4m2 2h11M3 12l2 2 3-4m2 2h11M3 18l2 2 3-4m2 2h11" />,
    trash: <><path d="M4 7h16m-9 4v6m3-6v6M9 7V4h6v3M6 7l1 13h10l1-13" /></>,
    circle: <circle cx="12" cy="12" r="8" strokeDasharray="3 3" />,
    play: <path d="M8 5l12 7-12 7Z" fill="currentColor" stroke="none" />,
    pause: <path d="M8 5v14m8-14v14" strokeWidth="3" />,
    send: <path d="m22 2-7 20-4-9-9-4 20-7ZM22 2 11 13" />,
    bot: <><rect x="4" y="7" width="16" height="13" rx="3" /><path d="M12 7V3m-3 10h.01m6 0h.01M2 12v3m20-3v3" /></>,

    chat: <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8v.5Z" />,
    shield: <path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Zm-4-11 3 3 5-6" />,
    folder: <path d="M3 7V4h6l2 3h10v13H3V7Z" />,
    video: <><rect x="3" y="5" width="14" height="14" rx="3" /><path d="m17 10 4-3v10l-4-3" /></>,
    sparkles: <path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3ZM20 2v4m-2-2h4" />,
    menu: <path d="M4 6h16M4 12h16M4 18h16" />,
    close: <path d="m6 6 12 12M6 18 18 6" />,
    globe: <><circle cx="12" cy="12" r="10" /><path d="M2 12h20M12 2a16 16 0 0 1 0 20 16 16 0 0 1 0-20Z" /></>,
    upload: (
      <>
        <path d="M12 16V3m-5 5 5-5 5 5" />
        <path d="M4 15v5a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5" />
      </>
    ),
    document: (
      <>
        <path d="M7 3h7l4 4v14H5V3h2zM14 3v5h4M8 12h7M8 16h7" />
      </>
    ),
    arrow: <path d="M5 12h14m-6-6 6 6-6 6" />,
    check: <path d="m5 12 4 4L19 6" />,
    search: (
      <>
        <circle cx="10" cy="10" r="6" />
        <path d="m15 15 5 5" />
      </>
    ),
    download: (
      <>
        <path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4" />
      </>
    ),
    clock: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    info: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 11v6m0-10v1" />
      </>
    ),
    edit: (
      <>
        <path d="m15 4 5 5L9 20H4v-5L15 4zM13 6l5 5" />
      </>
    ),
    up: <path d="m6 14 6-6 6 6" />,
    down: <path d="m6 10 6 6 6-6" />,
  };
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {shapes[name] || shapes.document}
    </svg>
  );
}
export function StatusBadge({ status }) {
  return (
    <span className={`badge status-${status}`}>
      {status === "reviewed" || status === "completed" ? (
        <Icon name="check" size={13} />
      ) : (
        <span className="status-dot" />
      )}
      {{
        draft: "Draft",
        reviewed: "Reviewed",
        queued: "Queued",
        processing: "Processing",
        completed: "Completed",
        failed: "Failed",
        uploaded: "Uploaded",
      }[status] || status}
    </span>
  );
}
export function ErrorMessage({ children, onRetry, retryLabel = "Try again" }) {
  return (
    <div className="error-message" role="alert">
      <Icon name="info" />
      <div>{children}</div>
      {onRetry && (
        <button className="button small secondary" onClick={onRetry}>
            {retryLabel}
        </button>
      )}
    </div>
  );
}
export function LoadingState({ label = "Loading…" }) {
  return <CompactProgress label="Loading" status={label} />;
}
export function EmptyState({ title, children }) {
  return (
    <div className="empty-state">
      <span className="empty-icon"><Icon name="document" size={30} /></span>
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
export function Downloads({ procedure, compact = false }) {
  return (
    <div className={`button-row downloads ${compact ? "compact" : ""}`}>
      {["docx", "pdf"].map((kind) =>
        procedure[`${kind}_available`] ? (
          <a
            className="button secondary"
            key={kind}
            href={documentUrl(procedure.id, kind)}
            aria-label={`Download ${kind.toUpperCase()} for ${procedure.title}`}
          >
            <Icon name="download" size={16} />
            {compact ? kind.toUpperCase() : `Download ${kind.toUpperCase()}`}
          </a>
        ) : (
          <span className="button unavailable" key={kind} aria-disabled="true">
            {kind.toUpperCase()} not ready
          </span>
        ),
      )}
    </div>
  );
}
export function ProcedureListItem({ procedure, onDelete }) {
  return (
    <article className="procedure-list-item">
      <div className={"list-icon " + procedure.review_status}>
        <Icon name="list" size={20} />
      </div>
      <div className="list-content">
        <h2><Link to={`/procedures/${procedure.id}`}>{procedure.title}</Link></h2>
        <p>{procedure.target_object || "Target not specified"}</p>
        <div className="list-meta">
          <StatusBadge status={procedure.review_status} />
          {procedure.review_recommended && <span className="quiet-tag review-tag">Review recommended</span>}
          <span>{procedure.steps.length} {procedure.steps.length === 1 ? "step" : "steps"}</span>
          {procedure.created_at && <span>· Created {new Date(procedure.created_at +
            (/Z$|[+-]\d\d:\d\d$/.test(procedure.created_at) ? "" : "Z")).toLocaleDateString(undefined, {
              day: "numeric", month: "short", year: "numeric",
            })}</span>}
        </div>
      </div>
      <div className="list-actions">
        <Downloads procedure={procedure} compact />
        <Link className="text-link list-assistant-link" to={`/assistant?procedure=${procedure.id}`}><Icon name="chat" size={15} />Ask AI</Link>
        <Link className="button primary" to={`/procedures/${procedure.id}`}>
          View / Review
          <Icon name="arrow" size={16} />
        </Link>
        {onDelete && <button className="button small danger-outline" type="button" aria-label={`Delete ${procedure.title}`}
          onClick={() => onDelete(procedure)}><Icon name="trash" size={15} />Delete</button>}
      </div>
    </article>
  );
}
