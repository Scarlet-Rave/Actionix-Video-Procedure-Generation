export default function ToolList({ tools, resolution }) {
  return (
    <section className="card tool-card">
      <div className="section-heading">
        <h2>Tools in the evidence</h2>
        <span className="quiet-tag">Read-only</span>
      </div>
      {resolution?.unresolved && (
        <div className="tool-uncertainty">
          <strong>Upstream tool identity unresolved</strong>
          <p>Candidate names are unconfirmed evidence hypotheses.</p>
          <p>Semantic candidate: {resolution.semantic_candidate}</p>
          <p>Localization candidate: {resolution.localization_candidate}</p>
        </div>
      )}
      {!tools.length ? (
        <p className="muted">No tools recorded.</p>
      ) : (
        <ul className="tool-list">
          {tools.map((tool) => (
            <li key={tool.id}>
              <div className="section-heading">
                <strong>{tool.name}</strong>
                <span className={`identity identity-${tool.identity_status}`}>
                  {tool.identity_status}
                </span>
              </div>
              <p>{tool.evidence}</p>
              {tool.uncertainty && (
                <p className="tool-uncertainty">{tool.uncertainty}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
