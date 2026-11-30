import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi } from "vitest";
import ProcedureStepCard from "../components/procedure_step_card";
import { procedure } from "./fixtures";

function fixture(status = "CONSISTENT") {
  return {
    ...procedure().steps[0],
    instruction: "Engage and manipulate the handheld tool.",
    action: "engaging and manipulating",
    confidence_level: "high",
    uncertainty: "",
    semantic_consistency: {
      status,
      note: "Compare the linked visual evidence; this is not a truth judgement.",
      upstream_action_tags: status === "SEMANTIC_DISAGREEMENT" ? ["WITHDRAW"] : ["MANIPULATE"],
      procedure_action_tags: ["ENGAGE", "MANIPULATE"],
      upstream_interpretations: [{
        segment_id: "S1",
        interpretation: { tool_motion: "withdrawing", uncertainty: "Direction uncertain." },
      }],
    },
  };
}

function show(step, tools = []) {
  return render(<ProcedureStepCard step={step} tools={tools} editing={false}
    onEdit={vi.fn()} onCancel={vi.fn()} onSave={vi.fn()} onMove={vi.fn()}
    first last busy={false} blocked={false} />);
}

describe("read-only semantic consistency", () => {
  it("does not warn on a consistent step", () => {
    show(fixture());
    expect(screen.queryByText(/Semantic disagreement\./)).not.toBeInTheDocument();
    expect(screen.queryByText("Review recommended", { exact: true })).not.toBeInTheDocument();
  });

  it("shows a restrained disagreement message and review recommendation", () => {
    show(fixture("SEMANTIC_DISAGREEMENT"));
    expect(screen.getByText(/Semantic disagreement\. Review/)).toBeInTheDocument();
    expect(screen.getByText("Review recommended", { exact: true })).toHaveAttribute("title", expect.stringContaining("Semantic disagreement"));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps action tags and source interpretation inside read-only evidence", async () => {
    show(fixture("SEMANTIC_DISAGREEMENT"));
    await userEvent.click(screen.getByText("View AI Evidence"));
    expect(screen.getByText("Semantic consistency")).toBeVisible();
    expect(screen.getByText("SEMANTIC DISAGREEMENT")).toBeVisible();
    expect(screen.getByText("Upstream visual action · S1")).toBeVisible();
    expect(screen.getByText("tool motion: withdrawing")).toBeVisible();
    expect(screen.getByText("WITHDRAW", { exact: true })).toBeVisible();
    expect(screen.getByText("ENGAGE, MANIPULATE", { exact: true })).toBeVisible();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("does not add a false warning for insufficient evidence", async () => {
    show(fixture("INSUFFICIENT_EVIDENCE"));
    expect(screen.queryByText(/Semantic disagreement\./)).not.toBeInTheDocument();
    expect(screen.queryByText("Review recommended", { exact: true })).not.toBeInTheDocument();
    await userEvent.click(screen.getByText("View AI Evidence"));
    expect(screen.getByText("INSUFFICIENT EVIDENCE")).toBeVisible();
  });

  it("retains unresolved-tool and uncertainty reasons alongside disagreement", () => {
    const value = fixture("SEMANTIC_DISAGREEMENT");
    value.confidence_level = "low";
    value.uncertainty = "Direction uncertain.";
    show(value, [{ identity_status: "unresolved" }]);
    const reason = screen.getByText("Review recommended", { exact: true });
    for (const text of ["Low evidence confidence", "Uncertainty recorded", "Tool identity unresolved", "Semantic disagreement"]) {
      expect(reason).toHaveAttribute("title", expect.stringContaining(text));
    }
  });
});
