import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { emptyWorkflow, persistWorkflow, WORKFLOW_SESSION_KEY } from "../state/workflow_session";

const video = { id: "11111111-2222-4333-8444-555555555555", filename: "Synthetic.mp4", duration: 60 };
const steps = (count = 8) => Array.from({ length: count }, (_, i) => ({ step: i + 1, start: i * 2, end: i * 2 + 1,
  english: `Position component ${i + 1}.`, malay: `Letakkan komponen ${i + 1}.`, tool: "hand", target: `component ${i + 1}`, precaution: null, support_level: "single_window" }));
function seed(count = 8, patch = {}) { persistWorkflow({ ...emptyWorkflow(), video, draft: { steps: steps(count) }, generationState: "generated", ...patch }); }
function backend(generate) {
  const fetch = vi.fn(async (url, options = {}) => {
    const path = new URL(url).pathname;
    const data = path === "/api/health" ? { database: "ok" } : path === "/api/recognition/status" ? { enabled: true, busy: false } :
      path === "/api/templates" || path === "/api/procedures" ? [] : path === "/api/assistant/release" ? { released: false } :
      path === "/api/assistant/procedures" ? { items: [], has_more: false } : null;
    if (data != null) return { ok: true, json: async () => structuredClone(data) };
    if (path === "/api/recognition/generate-draft-procedure" && generate) return generate(options);
    throw new Error(`Unexpected synthetic request ${path}`);
  }); vi.stubGlobal("fetch", fetch); return fetch;
}
function mount(path = "/procedure-preview") { return render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>); }
const posts = (fetch) => fetch.mock.calls.filter(([, options]) => options?.method === "POST");

describe("temporary Generated Procedure route", () => {
  it("always offers a disabled View action before generation and adds no sidebar destination", async () => {
    backend(); mount("/?workflow=preview");
    expect(screen.getByRole("button", { name: "View Generated Procedure" })).toBeDisabled();
    expect(screen.getByText("Available after procedure generation.")).toBeVisible();
    expect(within(screen.getByRole("navigation", { name: "Main navigation" })).getAllByRole("link").map(e => e.textContent)).toEqual(["Upload", "Procedures", "AI Assistant"]);
    expect(screen.queryByRole("region", { name: "Export Procedure" })).not.toBeInTheDocument();
  });
  it("disables View while generation is pending, then exposes a compact completion and navigates explicitly", async () => {
    let resolve; const pending = new Promise(done => { resolve = done; });
    persistWorkflow({ ...emptyWorkflow(), video }); const fetch = backend(() => pending); mount("/?workflow=preview"); const user = userEvent.setup();
    await waitFor(() => expect(screen.queryByText("Checking automated procedure service…")).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Generate bilingual procedure/ }));
    await screen.findByRole("progressbar");
    expect(screen.getByRole("button", { name: "View Generated Procedure" })).toBeDisabled();
    await act(async () => resolve({ ok: true, json: async () => ({ format: "CORE_DRAFT_PROCEDURE_V1", video: { video_id: video.id }, steps: steps() }) }));
    expect(await screen.findByText("8 bilingual steps ready for review")).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Step 1" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Export Procedure" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "View Generated Procedure" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Generated Procedure" })).toBeVisible();
    expect(posts(fetch).filter(([url]) => url.endsWith("/generate-draft-procedure"))).toHaveLength(1);
  });
  it.each(["missing", "invalid"])("fails safely on a direct route with a %s session", async (mode) => {
    if (mode === "invalid") sessionStorage.setItem(WORKFLOW_SESSION_KEY, JSON.stringify({ format: "invalid", draft: { steps: [] } }));
    const fetch = backend(); mount();
    expect(screen.getByRole("heading", { name: "No generated procedure yet" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Go to Upload" })).toHaveAttribute("href", "/?workflow=preview");
    expect(screen.queryByRole("region", { name: "Bilingual procedure" })).not.toBeInTheDocument();
    expect(posts(fetch)).toHaveLength(0);
    await userEvent.click(screen.getByRole("link", { name: "Go to Upload" }));
    expect(await screen.findByRole("heading", { name: "Turn instructional videos into step-by-step procedures" })).toBeVisible();
  });
  it.each([8, 20])("renders every one of %i synthetic steps with the existing read-only fields and top actions", (count) => {
    seed(count); const fetch = backend(); mount();
    const preview = screen.getByRole("region", { name: "Bilingual procedure" });
    expect(within(preview).getAllByRole("heading", { level: 3 })).toHaveLength(count);
    expect(within(preview).getByText("Position component 1.")).toHaveAttribute("lang", "en");
    expect(within(preview).getByText("Letakkan komponen 1.")).toHaveAttribute("lang", "ms");
    expect(within(preview).getByText("00:00.0 – 00:01.0")).toBeVisible();
    expect(within(preview).getByText("AI-generated draft — human review required")).toBeVisible();
    expect(within(document.querySelector(".draft-overview")).getByText("Draft", { exact: true })).toBeVisible();
    expect(within(document.querySelector(".draft-overview")).getByText("Not saved", { exact: true })).toBeVisible();
    expect(screen.getByRole("link", { name: /Open in AI Assistant/ })).toHaveAttribute("href", "/assistant?context=draft");
    expect(screen.getByRole("button", { name: "Export procedure", exact: true })).toBeVisible();
    expect(screen.getByRole("region", { name: "Export Procedure" })).toBeVisible();
    expect(screen.queryByRole("button", { name: /^(Save|Edit|Approve|Publish)$/ })).not.toBeInTheDocument();
    expect(posts(fetch)).toHaveLength(0);
  });
  it("preserves the same draft and selection across Preview, Upload, Library and a direct preview remount", async () => {
    seed(8, { selectedStep: 4 }); const fetch = backend(); const view = mount(); const user = userEvent.setup();
    const original = JSON.parse(sessionStorage.getItem(WORKFLOW_SESSION_KEY));
    await user.click(screen.getByRole("link", { name: "Back to Upload" }));
    expect(screen.getByRole("button", { name: "View Generated Procedure" })).toBeEnabled();
    expect(screen.queryByRole("heading", { name: "Step 4" })).not.toBeInTheDocument();
    await user.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("link", { name: "Procedures", exact: true }));
    await user.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("link", { name: "Upload", exact: true }));
    await user.click(screen.getByRole("button", { name: "View Generated Procedure" }));
    expect(document.getElementById("draft-step-4")).toHaveClass("draft-step-selected");
    view.unmount(); mount();
    expect(screen.getByRole("heading", { name: "Step 8" })).toBeVisible();
    const restored = JSON.parse(sessionStorage.getItem(WORKFLOW_SESSION_KEY));
    expect(restored.draft).toEqual(original.draft); expect(restored.video).toEqual(original.video); expect(restored.selectedStep).toBe(4);
    expect(posts(fetch)).toHaveLength(0);
  });
  it("validates a source hash against actual steps before focusing/highlighting and persisting selection", () => {
    seed(); backend(); mount("/procedure-preview#draft-step-5");
    expect(document.getElementById("draft-step-5")).toHaveClass("draft-step-selected");
    expect(document.getElementById("draft-step-5")).toHaveFocus();
    expect(JSON.parse(sessionStorage.getItem(WORKFLOW_SESSION_KEY)).selectedStep).toBe(5);
  });
  it.each([false, true])("focuses the single export section and respects reduced motion=%s", async (reduced) => {
    seed(); backend(); vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: reduced, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const original = HTMLElement.prototype.scrollIntoView;
    HTMLElement.prototype.scrollIntoView = vi.fn();
    try {
      mount(); await userEvent.click(screen.getByRole("button", { name: "Export procedure", exact: true }));
      expect(document.getElementById("preview-export")).toHaveFocus();
      expect(HTMLElement.prototype.scrollIntoView).toHaveBeenCalledWith({ behavior: reduced ? "auto" : "smooth", block: "start" });
      expect(screen.getAllByRole("region", { name: "Export Procedure" })).toHaveLength(1);
    } finally { if (original) HTMLElement.prototype.scrollIntoView = original; else delete HTMLElement.prototype.scrollIntoView; }
  });
  it("shows the clean empty route after confirmed workflow cleanup", async () => {
    seed(); const fetch = backend(); const view = mount(); const user = userEvent.setup();
    await user.click(screen.getByRole("link", { name: "Back to Upload" }));
    await user.click(screen.getByRole("button", { name: "Start new video" }));
    await user.click(screen.getByRole("button", { name: "Clear current workflow" }));
    expect(sessionStorage.getItem(WORKFLOW_SESSION_KEY)).toBeNull(); view.unmount(); mount();
    expect(screen.getByRole("heading", { name: "No generated procedure yet" })).toBeVisible();
    expect(posts(fetch)).toHaveLength(0);
  });
});
