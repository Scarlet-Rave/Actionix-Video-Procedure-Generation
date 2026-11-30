import { useEffect, useState } from "react";

const MAX_REQUESTS = 2;
const jobs = new Map();
const waiting = [];
let running = 0;

function drain() {
  while (running < MAX_REQUESTS && waiting.length) {
    const job = waiting.shift();
    if (job.controller.signal.aborted) continue;
    running += 1;
    void download(job);
  }
}

async function download(job) {
  const timer = setTimeout(() => job.controller.abort(), 10000);
  let result = { status: "failed" };
  try {
    const response = await fetch(job.url, { signal: job.controller.signal });
    if (response.status === 404) result = { status: "missing" };
    if (response.ok) {
      const image = await response.blob();
      if (image.type === "image/jpeg" && image.size) result = { status: "ready", image };
    }
  } catch {
    // Timeouts and network errors leave the written step and playback controls available.
  } finally {
    clearTimeout(timer);
    if (jobs.get(job.url) === job) jobs.delete(job.url);
    running -= 1;
    for (const receive of job.listeners) receive(result);
    drain();
  }
}

function subscribe(url, receive) {
  let job = jobs.get(url);
  if (!job) {
    job = { url, controller: new AbortController(), listeners: new Set() };
    jobs.set(url, job);
    waiting.push(job);
  }
  job.listeners.add(receive);
  drain();
  return () => {
    job.listeners.delete(receive);
    if (job.listeners.size || jobs.get(url) !== job) return;
    jobs.delete(url);
    const index = waiting.indexOf(job);
    if (index >= 0) waiting.splice(index, 1);
    job.controller.abort();
  };
}

export function useStepThumbnail(surface, url) {
  const [preview, setPreview] = useState(null);
  useEffect(() => {
    if (!url || !surface.current) return;
    let unsubscribe;
    let poster;
    const load = () => {
      setPreview({ url, status: "loading" });
      unsubscribe = subscribe(url, ({ status, image }) => {
        try {
          if (image) poster = URL.createObjectURL(image);
          setPreview({ url, status, poster });
        } catch {
          setPreview({ url, status: "failed" });
        }
      });
    };
    const observer = typeof IntersectionObserver === "function" && new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting) && !unsubscribe) {
        observer.disconnect();
        load();
      }
    }, { rootMargin: "240px" });
    if (observer) observer.observe(surface.current);
    else load();
    return () => {
      observer && observer.disconnect();
      unsubscribe?.();
      if (poster) URL.revokeObjectURL(poster);
    };
  }, [surface, url]);

  return preview?.url === url ? preview : { status: "idle" };
}
