import { draftProgress } from "../api/recognition";

// The timer only reads backend work counters. It never advances a percentage.
export function pollDraftProgress(videoId, requestId, signal, onProgress) {
  const controller = new AbortController();
  let stopped = false, timer;
  function stop() { stopped = true; clearTimeout(timer); controller.abort(); signal.removeEventListener("abort", stop); }
  async function poll() {
    try {
      const next = await draftProgress(videoId, requestId, controller.signal);
      if (!stopped) { onProgress(next); if (next.state !== "processing") { stop(); return; } }
    } catch { /* Reporting failure never fails/retries the generation request. Keep its last confirmed value. */ }
    if (!stopped) timer = setTimeout(poll, 1000);
  }
  signal.addEventListener("abort", stop, { once: true });
  if (signal.aborted) stop(); else timer = setTimeout(poll, 1000);
  return stop;
}
