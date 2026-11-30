import { afterEach, describe, expect, it, vi } from "vitest";
import { generateDraft } from "../api/recognition";
import React from "react";
import { render, screen } from "@testing-library/react";
import { GenerationProgress } from "../components/ai_workflow_status";

const video = "11111111-1111-4111-8111-111111111111";
const id = "22222222-2222-4222-8222-222222222222";
const response = (value) => ({ ok: true, status: 200, json: async () => value });
const result = { format: "CORE_DRAFT_PROCEDURE_V1", video: { video_id: video, duration_seconds: 3 },
  steps: [{ step: 1, start: 0, end: 2, english: "Rotate the toy.", malay: "Putarkan mainan.", target: "toy", tool: null }] };
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

describe("polled draft generation", () => {
  it("keeps Write markup stable as bilingual batch counts appear and change", () => {
    const progress = { state: "processing", phase: "language", progress_percent: 99 };
    const view = (language_batches) => React.createElement(GenerationProgress, { progress: { ...progress, language_batches } });
    const { container, rerender } = render(view(undefined));
    const markup = container.innerHTML;
    for (const completed of [0, 1, 2]) {
      rerender(view({ completed, total: 2 }));
      expect(screen.queryByText(/bilingual batches complete/)).not.toBeInTheDocument();
      expect(screen.getByText("Generating bilingual instructions…")).toBeVisible();
      expect(screen.getByText("Write")).toHaveAttribute("aria-current", "step");
      expect(container.innerHTML).toBe(markup); // No added paragraph, placeholder or count-driven layout change.
    }
    rerender(view(undefined));
    expect(container.innerHTML).toBe(markup);
  });
  it("preserves real Write percentages and progress-bar widths", () => {
    const view = (completed, progress_percent) => React.createElement(GenerationProgress, { progress: {
      state: "processing", phase: "language", progress_percent, language_batches: { completed, total: 2 } } });
    const { container, rerender } = render(view(0, 54));
    for (const [completed, percent] of [[0, 54], [1, 71], [2, 99]]) {
      rerender(view(completed, percent));
      expect(screen.getByRole("progressbar", { name: "Procedure generation progress" })).toHaveAttribute("aria-valuenow", String(percent));
      expect(screen.getByText(`${percent}%`)).toBeVisible();
      expect(container.querySelector('.generation-progress-track > span')).toHaveStyle({ width: `${percent}%` });
      expect(screen.queryByText(/bilingual batches complete/)).not.toBeInTheDocument();
    }
  });
  it.each([
    ["preparing", "processing", "Preparing video…"],
    ["recognition", "processing", "Recognizing actions…"],
    ["organizing", "processing", "Organizing procedure…"],
    ["preview", "processing", "Preparing preview…"],
    ["completed", "completed", "Preparing preview…"],
    ["failed", "failed", "Procedure generation could not be completed."],
    ["cancelled", "cancelled", "Generation stopped."],
  ])("preserves %s feedback", (phase, state, message) => {
    render(React.createElement(GenerationProgress, { progress: { phase, state, progress_percent: 54,
      total_windows: 5, completed_windows: 3, language_batches: { completed: 1, total: 2 } } }));
    expect(screen.getByText(message)).toBeVisible();
    expect(screen.getByText("3 of 5 recognition windows complete")).toBeVisible();
    expect(screen.queryByText(/bilingual batches complete/)).not.toBeInTheDocument();
  });
  it("submits once, polls and consumes a saved result", async () => {
    vi.useFakeTimers(); const onProgress = vi.fn();
    const fetch = vi.fn().mockResolvedValueOnce(response({ format: "CORE_DRAFT_TASK_V1", request_id: id, video_id: video, state: "processing" }))
      .mockResolvedValueOnce(response({ format: "CORE_DRAFT_TASK_V1", request_id: id, video_id: video, state: "completed", result }));
    vi.stubGlobal("fetch", fetch);
    const pending = generateDraft(video, undefined, id, onProgress);
    await vi.advanceTimersByTimeAsync(1001);
    expect((await pending).steps).toHaveLength(1);
    expect(fetch.mock.calls.filter(([, options]) => options.method === "POST")).toHaveLength(1);
    expect(fetch.mock.calls[0][1].headers["X-Draft-Async"]).toBe("true");
    expect(fetch.mock.calls[1][0]).toContain(`/draft-tasks/${id}?video_id=${video}`);
  });
  it("uses an existing completed same-video task without another generation", async () => {
    const fetch = vi.fn().mockResolvedValue(response({ format: "CORE_DRAFT_TASK_V1", request_id: id, video_id: video, state: "completed", result }));
    vi.stubGlobal("fetch", fetch);
    expect((await generateDraft(video, undefined, id)).steps).toHaveLength(1);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
  it("rejects wrong-source status and never retries POST", async () => {
    const fetch = vi.fn().mockResolvedValue(response({ format: "CORE_DRAFT_TASK_V1", request_id: id, video_id: id, state: "completed", result }));
    vi.stubGlobal("fetch", fetch);
    await expect(generateDraft(video, undefined, id)).rejects.toThrow("Invalid draft task");
    expect(fetch).toHaveBeenCalledTimes(1);
  });
  it("reports terminal timeout without starting another request", async () => {
    const fetch = vi.fn().mockResolvedValue(response({ format: "CORE_DRAFT_TASK_V1", request_id: id, video_id: video, state: "failed", error_status: 504 }));
    vi.stubGlobal("fetch", fetch);
    await expect(generateDraft(video, undefined, id)).rejects.toMatchObject({ status: 504 });
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
