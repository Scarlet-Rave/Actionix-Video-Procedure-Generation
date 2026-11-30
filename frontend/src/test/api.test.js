import { describe, it, expect, vi } from "vitest";
import { request, apiUrl } from "../api/client";
import { updateStep, updateProcedure, listProcedures } from "../api/procedures";
import { uploadVideo } from "../api/videos";
import { videoError } from "../utils/format";
const ok = (value) => ({ ok: true, status: 200, json: async () => value });
describe("API boundary", () => {
  it("encodes search and keeps the backend base URL centralized", async () => {
    const fetch = vi.fn().mockResolvedValue(ok([]));
    vi.stubGlobal("fetch", fetch);
    await listProcedures({ search: "tool & target", offset: 20 });
    expect(fetch.mock.calls[0][0]).toBe(
      apiUrl("/procedures?search=tool+%26+target&offset=20&limit=20"),
    );
  });
  it("sends only editable step wording, never machine evidence", async () => {
    const fetch = vi.fn().mockResolvedValue(ok({}));
    vi.stubGlobal("fetch", fetch);
    await updateStep("p", "s", {
      instruction: "Edited",
      action: "Move",
      tool: "tool",
      target: "target",
      start_time: 5,
      confidence_level: "high",
      uncertainty: "",
    });
    const options = fetch.mock.calls[0][1];
    expect(options.method).toBe("PATCH");
    expect(JSON.parse(options.body)).toEqual({
      instruction: "Edited",
      action: "Move",
      tool: "tool",
      target: "target",
    });
  });
  it("restricts metadata and preserves an explicit null target", async () => {
    const fetch = vi.fn().mockResolvedValue(ok({}));
    vi.stubGlobal("fetch", fetch);
    await updateProcedure("p", {
      title: "Reviewed title",
      target_object: null,
      review_status: "reviewed",
    });
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({
      title: "Reviewed title",
      target_object: null,
    });
  });
  it("lets the browser set multipart boundaries", async () => {
    const fetch = vi.fn().mockResolvedValue(ok({}));
    vi.stubGlobal("fetch", fetch);
    await uploadVideo(new File(["x"], "video.mp4", { type: "video/mp4" }));
    const options = fetch.mock.calls[0][1];
    expect(options.body).toBeInstanceOf(FormData);
    expect(options.headers["Content-Type"]).toBeUndefined();
  });
  it("handles HTTP and connection errors with understandable messages", async () => {
    const fetch = vi
      .fn()
      .mockResolvedValue({
        ok: false,
        status: 503,
        json: async () => ({ detail: "private server text" }),
      });
    vi.stubGlobal("fetch", fetch);
    await expect(request("/procedures")).rejects.toThrow(
      "backend could not complete",
    );
    fetch.mockRejectedValue(new TypeError("network"));
    await expect(request("/procedures")).rejects.toThrow(
      "Cannot reach the backend",
    );
  });
  it("rejects empty, unsupported and oversized videos", () => {
    expect(videoError(new File([], "v.mp4"))).toMatch(/empty/);
    expect(videoError(new File(["x"], "v.txt"))).toMatch(/Choose an MP4/);
    expect(videoError({ name: "v.mp4", size: 536870913 })).toMatch(/smaller/);
    expect(videoError(new File(["x"], "v.mp4"))).toBe("");
  });
});
