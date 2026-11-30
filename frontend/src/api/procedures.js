import { request, apiUrl, editable } from "./client";
const path = (id) => `/procedures/${encodeURIComponent(id)}`;
export const listProcedures = (
  { search = "", offset = 0, limit = 20 } = {},
  signal,
) =>
  request(`/procedures?${new URLSearchParams({ search, offset, limit })}`, {
    signal,
  });
export async function saveGeneratedDraft(videoId, receipt, signal) {
  const result = await request("/procedures/generated-drafts", {
    method: "POST", body: JSON.stringify({ video_id: videoId, save_receipt: receipt }), signal, timeout: 20000,
  });
  if (result?.procedure_id !== receipt) throw new Error("Invalid saved procedure identity.");
  return result.procedure_id;
}
export const countProcedures = (signal) => request("/procedures/count", { signal, timeout: 10000 });
export const deleteProcedure = (id) => request(path(id), { method: "DELETE" });
export const deleteAllProcedures = (confirmation, count) => request("/procedures", {
  method: "DELETE", body: JSON.stringify({ confirmation, expected_count: count }),
});
export const getProcedure = (id, signal) => request(path(id), { signal });
export const updateProcedure = (id, values) =>
  request(path(id), {
    method: "PATCH",
    body: JSON.stringify(
      editable(values, ["title", "summary", "target_object"]),
    ),
  });
export const updateStep = (id, stepId, values) =>
  request(`${path(id)}/steps/${encodeURIComponent(stepId)}`, {
    method: "PATCH",
    body: JSON.stringify(
      editable(values, ["instruction", "action", "tool", "target"]),
    ),
  });
export const reorderSteps = (id, stepIds) =>
  request(`${path(id)}/steps/order`, {
    method: "PUT",
    body: JSON.stringify({ step_ids: stepIds }),
  });
export const approveProcedure = (id) =>
  request(`${path(id)}/review`, { method: "POST" });
export const generateDocuments = (id) =>
  request(`${path(id)}/documents`, { method: "POST", timeout: 180000 });
export const documentUrl = (id, kind) => apiUrl(`${path(id)}/download/${kind}`);
