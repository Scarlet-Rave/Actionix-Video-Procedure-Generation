export const procedureId = "89bcd6ca-11e3-406d-8bc4-1bd65dca4148";
export function procedure() {
  return {
    id: procedureId,
    video_id: "video-1",
    title: "Observed tool interaction",
    summary: "An evidence-based draft.",
    target_object: "test target",
    review_status: "reviewed",
    reviewed_at: "2026-10-15T12:00:00",
    review_recommended: true,
    docx_available: true,
    pdf_available: true,
    created_at: "2026-10-15T11:00:00",
    updated_at: "2026-10-15T12:00:00",
    tools: [
      {
        id: "tool-1",
        name: "handheld tool",
        identity_status: "unresolved",
        evidence: "A tool is visible.",
        uncertainty: "Exact identity unresolved.",
      },
    ],
    steps: [1, 2].map((n) => ({
      id: "step-" + n,
      step_number: n,
      instruction: "Original instruction " + n + ".",
      action: n === 1 ? "manipulate" : "withdraw",
      tool: "handheld tool",
      target: "test target",
      start_time: n - 1,
      end_time: n,
      confidence_level: n === 1 ? "low" : "medium",
      evidence_summary: "Visible interaction.",
      uncertainty: "Rotation direction uncertain.",
      evidence_periods: [{ start_time: n - 1, end_time: n }],
      source_references: { source_segments: ["R1-S" + n] },
    })),
    supporting_transitions: [],
    unresolved_observations: ["Tool identity unresolved."],
    original_ai: {
      title: "Original AI title",
      summary: "Original AI summary",
      steps: [1, 2].map((n) => ({
        step_number: n,
        instruction: "Original instruction " + n + ".",
        action: "manipulate",
        tool: "handheld tool",
        target: "test target",
      })),
    },
  };
}
export const job = {
  id: "job-1",
  video_id: "video-1",
  status: "processing",
  current_stage: "motion_segmentation",
  progress_percent: 45,
  procedure_id: procedureId,
};
