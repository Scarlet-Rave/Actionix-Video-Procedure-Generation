import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { previewDraft } from "../api/recognition";
import AutomatedDraftPreview from "../components/automated_draft_preview";
import ProcedureStepCard from "../components/procedure_step_card";

const videoId = "11111111-1111-4111-8111-111111111111";
function draft(organized = true) {
  return { format: "CORE_DRAFT_PROCEDURE_V1", video: { video_id: videoId }, steps: [
    { step: 1, event_index: 0, start: 0, end: 2, english: "Pick up the cabin.", malay: "Angkat kabin.",
      detected_action: { label: "pick up cabin" }, tool: null, target: "cabin", precaution: null, support_level: "single_window",
      ...(organized ? { organization: metadata("supporting_observation") } : {}) },
    { step: 2, event_index: 1, start: 1, end: 3, english: "Position the cabin.", malay: "Letakkan kabin.",
      detected_action: { label: "position cabin" }, tool: null, target: "cabin", precaution: null, support_level: "single_window",
      ...(organized ? { organization: metadata("primary_operation") } : {}) },
  ] };
}
function metadata(role) {
  return { policy: "exact_target_adjacent_v1", role, group_number: 1, primary_event_index: 1,
    supporting_event_indices: [0], raw_fused_disagreement_window_indices: [],
    review_reasons: [{ code: "single_window", message: "Only one recognition window supports this event; verify it against the video." }],
    metadata_unavailable: ["calibrated_confidence", "raw_action_comparison"] };
}

describe("optional deterministic procedure organization", () => {
  it("renders both original bilingual sentences in chronology, labels observations and review reasons without probabilities", () => {
    const parsed = previewDraft(draft(), videoId);
    render(<AutomatedDraftPreview draft={parsed} videoId={videoId} />);
    expect(screen.getByText(/1 primary operations; 1 linked supporting observations/)).toBeVisible();
    expect(screen.getByRole("heading", { name: /Supporting observation.*source step 1/ })).toBeVisible();
    expect(screen.getByRole("heading", { name: /Primary operation.*source step 2/ })).toBeVisible();
    expect(screen.getAllByText("Needs verification")).toHaveLength(2);
    expect(screen.getAllByText(/Raw\/fused comparison metadata is unavailable/)).toHaveLength(2);
    const cards = document.querySelectorAll(".draft-step");
    expect(within(cards[0]).getByText("Pick up the cabin.")).toBeVisible();
    expect(within(cards[0]).getByText("Angkat kabin.")).toBeVisible();
    expect(within(cards[1]).getByText("Position the cabin.")).toBeVisible();
    expect(screen.getAllByText(/Calibrated confidence is unavailable/)).toHaveLength(2);
    expect(document.body.textContent).not.toMatch(/\d+%|incorrect prediction/i);
    expect(screen.getByText("Recognized action: pick up cabin")).toBeVisible();
  });

  it("retains baseline presentation when organization is absent", () => {
    const parsed = previewDraft(draft(false), videoId);
    expect(parsed.steps[0]).not.toHaveProperty("organization");
    render(<AutomatedDraftPreview draft={parsed} videoId={videoId} />);
    expect(screen.getByRole("heading", { name: "Step 1" })).toBeVisible();
    expect(screen.queryByText("Needs verification")).not.toBeInTheDocument();
    expect(screen.queryByText(/primary operations;/)).not.toBeInTheDocument();
  });

  it("rejects partial or invented links while keeping source step identities", () => {
    const incomplete = draft(); delete incomplete.steps[1].organization;
    expect(() => previewDraft(incomplete, videoId)).toThrow(/Incomplete/);
    const wrong = draft(); wrong.steps[0].organization.primary_event_index = 99;
    expect(() => previewDraft(wrong, videoId)).toThrow(/Invalid organization source link/);
    const duplicate = draft(); duplicate.steps[1].event_index = 0;
    expect(() => previewDraft(duplicate, videoId)).toThrow(/Duplicate source/);
  });

  it("keeps a questionable class visible, unchanged and linked to its original source step", () => {
    const raw = draft();
    raw.steps[0].english = "Clap your hands."; raw.steps[0].malay = "Tepukkan tangan.";
    raw.steps[0].detected_action.label = "clap hand";
    raw.steps[0].organization = { ...metadata("unclassified_event"), group_number: 2, primary_event_index: null, supporting_event_indices: [] };
    raw.steps[1].organization.supporting_event_indices = [];
    render(<AutomatedDraftPreview draft={previewDraft(raw, videoId)} videoId={videoId} />);
    expect(screen.getByText("Clap your hands.")).toBeVisible();
    expect(screen.getByText("Tepukkan tangan.")).toBeVisible();
    expect(document.getElementById("draft-step-1")).toBeInTheDocument();
  });

  it("saved reviewer distinguishes observations, preserves unrelated warnings and avoids invented confidence", () => {
    const meta = metadata("supporting_observation");
    const step = { id: "synthetic", step_number: 1, instruction: "Pick up the cabin.", instruction_ms: "Angkat kabin.",
      action: "pick up cabin", tool: "", target: "cabin", start_time: 0, end_time: 2,
      source_references: { draft_organization: meta }, warnings: ["An unrelated useful warning."], confidence_level: null };
    render(<ProcedureStepCard step={step} videoId={videoId} tools={[]} />);
    expect(screen.getByText("English observation")).toBeVisible();
    expect(screen.getByText("Needs verification")).toBeVisible();
    expect(screen.getByText("An unrelated useful warning.")).toBeVisible();
    expect(screen.queryByText("Executable step")).not.toBeInTheDocument();
    expect(screen.queryByText("Evidence confidence not recorded")).not.toBeInTheDocument();
  });
});
