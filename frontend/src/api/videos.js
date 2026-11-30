import { request } from "./client";
export function uploadVideo(file, signal) {
  const body = new FormData();
  body.append("file", file);
  return request("/videos", { method: "POST", body, timeout: 600000, signal });
}
export const getVideo = (id, signal) =>
  request(`/videos/${encodeURIComponent(id)}`, { signal });
