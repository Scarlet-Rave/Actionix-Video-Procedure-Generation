import { Link } from "react-router-dom";
import { ErrorMessage, Icon } from "./common";

export default function DraftSaveStatus({ savedDraft, retrySave, disabled, showLink = true }) {
  if (savedDraft?.status === "saving") return <p className="quiet-note" role="status">Saving to Procedures…</p>;
  if (savedDraft?.status === "saved") return <div className="draft-saved-status" role="status">
    <Icon name="check" size={15} /><span>Saved to Procedures</span>
    {showLink && <Link to={`/procedures/${savedDraft.procedureId}`}>Open saved procedure</Link>}
  </div>;
  if (savedDraft?.status === "deleted") return <p className="quiet-note" role="status">Removed from Procedures. This preview is still available.</p>;
  if (savedDraft?.status === "failed") return <ErrorMessage retryLabel="Retry saving"
    onRetry={savedDraft.receipt && !disabled ? retrySave : undefined}>
    Procedure generated, but automatic saving failed.
    {!savedDraft.receipt && <p>The server could not prepare a save receipt. You can still review this draft.</p>}
  </ErrorMessage>;
  return null;
}
