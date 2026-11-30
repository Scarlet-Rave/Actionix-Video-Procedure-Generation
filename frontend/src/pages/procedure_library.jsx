import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { deleteAllProcedures, deleteProcedure, listProcedures } from "../api/procedures";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import ProcedureDeleteDialog from "../components/procedure_delete_dialog";
import {
  Icon,
  ProcedureListItem,
  ErrorMessage,
  LoadingState,
  EmptyState,
} from "../components/common";
const PAGE_SIZE = 20;
function FilterOptions({ label, options, value, onChange }) {
  return <div className="filter-options"><span aria-hidden="true">{label}</span><div className="segmented" role="group" aria-label={label}>
    {options.map(([key, text]) => <button key={key} type="button" aria-pressed={value === key}
      onClick={() => onChange(key)}>{text}</button>)}
  </div></div>;
}
export default function ProcedureLibrary() {
  const { markProceduresDeleted } = useAutomatedWorkflow();
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const [notice, setNotice] = useState("");
  const deletion = useRef(false);
  const [params, setParams] = useSearchParams();
  const search = params.get("search") || "";
  const statusFilter = ["draft", "reviewed"].includes(params.get("status")) ? params.get("status") : "all";
  const exportFilter = ["docx", "pdf"].includes(params.get("export")) ? params.get("export") : "all";
  const parsed = Number(params.get("page") || 1);
  const page =
    Number.isSafeInteger(parsed) && parsed > 0 && parsed < 100000 ? parsed : 1;
  const [query, setQuery] = useState(search),
    [data, setData] = useState([]),
    [loading, setLoading] = useState(true),
    [error, setError] = useState(""),
    [attempt, setAttempt] = useState(0);
  useEffect(() => setQuery(search), [search]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    listProcedures(
      { search, offset: (page - 1) * PAGE_SIZE, limit: PAGE_SIZE },
      controller.signal,
    )
      .then((items) => { if (!controller.signal.aborted) setData(items); })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [search, page, attempt]);
  function go(value) {
    setParams({
      ...(search ? { search } : {}),
      ...(statusFilter !== "all" ? { status: statusFilter } : {}),
      ...(exportFilter !== "all" ? { export: exportFilter } : {}),
      ...(value > 1 ? { page: String(value) } : {}),
    });
  }
  function filter(key, value) {
    const next = new URLSearchParams(params);
    if (value === "all") next.delete(key); else next.set(key, value);
    setParams(next);
  }
  function chooseDeletion(target) {
    setDeleteTarget(target);
    setDeleteError("");
    setNotice("");
  }
  async function remove(phrase, count) {
    const all = deleteTarget === "all";
    if (deletion.current || !deleteTarget || (all && phrase !== "DELETE ALL")) return;
    deletion.current = true;
    setDeleting(true);
    setDeleteError("");
    try {
      const result = await (all ? deleteAllProcedures(phrase, count) : deleteProcedure(deleteTarget.id));
      const ids = result?.deleted_ids;
      if (!Array.isArray(ids) || (!all && !ids.includes(deleteTarget.id))) throw new Error("Deletion could not be confirmed. Refresh the library.");
      markProceduresDeleted(ids);
      setDeleteTarget(null);
      setNotice(all ? `${ids.length} saved procedures deleted.` : "Saved procedure deleted.");
      if (all && page > 1) go(1);
      else if (page > 1 && data.length === 1 && data[0].id === deleteTarget.id) go(page - 1);
      setAttempt((value) => value + 1);
    } catch (failure) {
      setDeleteError(failure.message);
    } finally {
      deletion.current = false;
      setDeleting(false);
    }
  }
  const visible = data.filter((item) =>
    (statusFilter === "all" || item.review_status === statusFilter) &&
    (exportFilter === "all" || item[`${exportFilter}_available`]),
  );
  return (
    <>
      <div className="library-intro">
        <div>
          <span className="eyebrow">Library</span>
          <h1>Procedures</h1>
          <p>
            Saved procedures, newest first. Open one to edit, approve and generate documents.
          </p>
        </div>
        <div className="button-row library-actions">
          <Link className="button primary" to="/"><Icon name="upload" size={17} />Upload a video</Link>
          <button type="button" className="button danger-outline" onClick={() => chooseDeletion("all")}><Icon name="trash" size={16} />Delete All</button>
        </div>
      </div>
      {notice && <p className="success-message" role="status">{notice}</p>}
      {deleteTarget && <ProcedureDeleteDialog target={deleteTarget} busy={deleting} error={deleteError}
        onClose={() => setDeleteTarget(null)} onConfirm={remove} />}
      <form
        className="search-form"
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          setParams({ ...(query.trim() ? { search: query.trim() } : {}),
            ...(statusFilter !== "all" ? { status: statusFilter } : {}),
            ...(exportFilter !== "all" ? { export: exportFilter } : {}) });
        }}
      >
        <label className="sr-only" htmlFor="procedure-search">Search procedures</label>
        <div className="search-controls">
          <div className="search-input">
            <Icon name="search" />
            <input
              id="procedure-search"
              type="search"
              value={query}
              maxLength={200}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search by title, target or tool"
            />
          </div>
          <button className="button primary"><Icon name="search" size={16} />Search</button>
          {(search || statusFilter !== "all" || exportFilter !== "all") && (
            <button
              className="button secondary"
              type="button"
              onClick={() => {
                setQuery("");
                setParams({});
              }}
            >
              Clear
            </button>
          )}
        </div>
        <div className="library-filters">
          <FilterOptions label="Review status" value={statusFilter} onChange={(value) => filter("status", value)}
            options={[["all", "All"], ["draft", "Draft"], ["reviewed", "Reviewed"]]} />
          <FilterOptions label="Document availability" value={exportFilter} onChange={(value) => filter("export", value)}
            options={[["all", "All"], ["docx", "DOCX ready"], ["pdf", "PDF ready"]]} />
          <p className="quiet-note">Filters apply to the current page.</p>
        </div>
      </form>
      <div className="results-heading">
        <h2>{search ? `Results for “${search}”` : "Saved procedures"}</h2>
        <span className="muted">
          {!loading && !error
            ? `${visible.length} shown · Page ${page}`
            : "Evidence-based drafts"}
        </span>
      </div>
      {loading ? (
        <LoadingState label="Loading procedures…" />
      ) : error ? (
        <ErrorMessage onRetry={() => setAttempt((n) => n + 1)}>
          {error}
        </ErrorMessage>
      ) : visible.length ? (
        <div className="procedure-list">
          {visible.map((item) => (
            <ProcedureListItem procedure={item} key={item.id} onDelete={chooseDeletion} />
          ))}
        </div>
      ) : (
        <EmptyState
          title={
            data.length ? "No procedures match these filters" : search ? "No matching procedures" : "No procedures on this page"
          }
        >
          {data.length ? "Choose another review status or document filter to see more results on this page." : search
            ? "Try another title, target or tool name."
            : "Upload a video and complete analysis to create an evidence-based draft."}
        </EmptyState>
      )}
      <nav className="pagination" aria-label="Pagination">
        <button
          className="button secondary"
          disabled={page === 1 || loading}
          onClick={() => go(page - 1)}
        >
          Previous
        </button>
        <span>Page {page}</span>
        <button
          className="button secondary"
          disabled={data.length < PAGE_SIZE || loading || !!error}
          onClick={() => go(page + 1)}
        >
          Next
        </button>
      </nav>
    </>
  );
}
