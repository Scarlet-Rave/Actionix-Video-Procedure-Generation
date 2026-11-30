import { request } from "./client";
export const createJob = (videoId) =>
  request(`/videos/${encodeURIComponent(videoId)}/jobs`, { method: "POST" });
export const getJob = (id, signal) =>
  request(`/jobs/${encodeURIComponent(id)}`, { signal, timeout: 15000 });

export const retryJob = (id) => request(`/jobs/${encodeURIComponent(id)}/retry`, { method: "POST" });
