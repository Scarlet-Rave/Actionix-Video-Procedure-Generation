export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");
export function apiUrl(path) {
  return `${API_BASE_URL}/api${path}`;
}
export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}
export async function request(
  path,
  { signal, timeout = 120000, ...options } = {},
) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  const forwardAbort = () => controller.abort(signal.reason);
  if (signal?.aborted) controller.abort();
  signal?.addEventListener("abort", forwardAbort, { once: true });
  try {
    const response = await fetch(apiUrl(path), {
      ...options,
      signal: controller.signal,
      headers: {
        ...(options.body && !(options.body instanceof FormData)
          ? { "Content-Type": "application/json" }
          : {}),
        ...options.headers,
      },
    });
    if (!response.ok) {
      let detail;
      try {
        detail = (await response.json()).detail;
      } catch {
        /* response may be empty */
      }
      const fallback =
        response.status === 404
          ? "This record could not be found."
          : response.status === 409
            ? "This record is busy or has changed. Refresh and try again."
            : response.status >= 500
              ? "The backend could not complete this request. Please try again."
              : "Please check your input and try again.";
      throw new ApiError(
        typeof detail === "string" && response.status < 500 ? detail : fallback,
        response.status,
      );
    }
    if (response.status === 204) return null;
    return await response.json();
  } catch (error) {
    if (signal?.aborted)
      throw new DOMException("Request cancelled", "AbortError");
    if (error instanceof ApiError) throw error;
    throw new ApiError(
      controller.signal.aborted
        ? "The request timed out. Check the current state before trying again."
        : "Cannot reach the backend. Check that it is running and try again.",
    );
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", forwardAbort);
  }
}
export const health = (signal) =>
  request("/health", { signal, timeout: 10000 });
export function editable(values, keys) {
  return Object.fromEntries(
    keys
      .filter((key) => values[key] !== undefined)
      .map((key) => [key, values[key]]),
  );
}
