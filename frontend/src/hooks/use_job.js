import { useEffect, useState } from "react";
import { getJob } from "../api/jobs";
import { isActiveJob } from "../utils/format";
export function useJob(jobId) {
  const [job, setJob] = useState(null),
    [error, setError] = useState(""),
    [attempt, setAttempt] = useState(0);
  useEffect(() => {
    setJob(null);
    setError("");
    if (!jobId) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const value = await getJob(jobId, controller.signal);
        if (controller.signal.aborted) return;
        setJob(value);
        setError("");
        if (isActiveJob(value)) timer = setTimeout(poll, 3000);
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message);
      }
    }
    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [jobId, attempt]);
  return { job, error, refresh: () => setAttempt((n) => n + 1) };
}
