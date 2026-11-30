import { useState } from "react";
import { Icon } from "./common";
export default function ProcedureMetadata({
  procedure,
  editing,
  onEdit,
  onCancel,
  onSave,
  busy,
  blocked,
}) {
  const [form, setForm] = useState({});
  function edit() {
    setForm({
      title: procedure.title,
      summary: procedure.summary,
      target_object: procedure.target_object || "",
    });
    onEdit();
  }
  return (
    <section className={`card metadata-card ${editing ? "metadata-editing" : ""}`}>
      <div className="section-heading">
        <h2>Procedure overview</h2>
        {!editing && (
          <button
            className="button small secondary"
            disabled={busy || blocked}
            onClick={edit}
          >
            <Icon name="edit" size={14} />
            Edit details
          </button>
        )}
      </div>
      {editing ? (
        <form
          className="edit-form"
          onSubmit={(event) => {
            event.preventDefault();
            onSave({ ...form, target_object: form.target_object || null });
          }}
        >
          <label htmlFor="procedure-title">
            Title
            <input
              id="procedure-title"
              value={form.title}
              maxLength={512}
              required
              onChange={(event) =>
                setForm({ ...form, title: event.target.value })
              }
              disabled={busy}
            />
          </label>
          <label htmlFor="procedure-summary">
            Summary
            <textarea
              id="procedure-summary"
              rows={4}
              value={form.summary}
              maxLength={65535}
              required
              onChange={(event) =>
                setForm({ ...form, summary: event.target.value })
              }
              disabled={busy}
            />
          </label>
          <label htmlFor="procedure-target">
            Target object
            <input
              id="procedure-target"
              value={form.target_object}
              maxLength={512}
              onChange={(event) =>
                setForm({ ...form, target_object: event.target.value })
              }
              disabled={busy}
            />
          </label>
          <div className="button-row">
            <button
              className="button primary"
              disabled={busy || !form.title?.trim() || !form.summary?.trim()}
            >
              Save details
            </button>
            <button
              className="button secondary"
              type="button"
              disabled={busy}
              onClick={onCancel}
            >
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <>
          <p className="summary-text">{procedure.summary}</p>
          <dl className="metadata-line">
            <dt>Main target</dt>
            <dd>{procedure.target_object || "Not specified"}</dd>
            <dt>Evidence steps</dt>
            <dd>{procedure.steps.length}</dd>
          </dl>
        </>
      )}
    </section>
  );
}
