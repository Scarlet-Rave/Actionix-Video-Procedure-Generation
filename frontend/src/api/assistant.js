import { request, ApiError } from "./client";

export const askProcedure = async (procedureId, question, signal) => {
  try {
    return await request("/assistant/chat", {
    method: "POST",
    body: JSON.stringify({ procedure_id: procedureId || null, question }),
    signal,
    timeout: 660000,
    });
  } catch (error) {
    if (error.status === 504 || (error.status === 0 && /timed out/i.test(error.message)))
      throw new ApiError("The AI Assistant took too long to respond. The local AI model may still be loading.", 504);
    // Keep specific-procedure behavior and the shared API client's sanitization.
    if (!procedureId && [502, 503, 504].includes(error.status)) {
      const message = error.status === 503
        ? "The local AI Assistant is unavailable. Check Ollama and the backend assistant log, then try again."
        : error.status === 504
          ? "The AI Assistant took too long to respond. The local AI model may still be loading."
          : "The AI Assistant request or answer was rejected. Check the backend assistant log for details.";
      throw new ApiError(message, error.status);
    }
    throw error;
  }
};

export const listAssistantSources = (offset = 0, signal) =>
  request(`/assistant/procedures?${new URLSearchParams({ limit: 100, offset })}`, { signal });

// Explicit display-only projection: never send the original recognition response.
export function draftAssistantContext(draft, video) {
  return {
    video: { video_id: video.id, filename: video.filename.split(/[\\/]/).at(-1), duration_seconds: Number.isFinite(video.duration) ? video.duration : null },
    steps: draft.steps.map(({ step, start, end, english, malay, tool, target, precaution }) =>
      ({ step, start, end, english, malay, tool: tool ?? null, target, precaution: precaution ?? null })),
  };
}

export function assistantMessage(error) {
  if (error.status === 409) return "Another AI request is running. Wait for it to finish, then try again.";
  if (error.status === 503) return "The local AI service is unavailable. Make sure Ollama is running and try again.";
  if (error.status === 504 || (error.status === 0 && /timed out/i.test(error.message))) return "The AI Assistant took too long to respond. The local AI model may still be loading.";
  if (error.status === 0) return "The local AI service could not be reached. Make sure Ollama and the backend are running.";
  if (error.status === 413) return "This draft is too long for the assistant to read safely. No question was sent to the AI model.";
  if (error.status === 400 || error.status === 422) return "The assistant could not read this draft or question. Check your input and try again.";
  return "The AI Assistant could not answer this question. Please try again. Your draft has not changed.";
}

export async function askDraftProcedure(context, question, selectedStep, signal) {
  try {
    const answer = await request("/assistant/chat", {
      method: "POST", body: JSON.stringify({ draft_context: context, selected_step: selectedStep || null, question }),
      signal, timeout: 660000,
    });
    if (answer.retrieval_scope !== "draft_preview" || answer.advisory_only !== true ||
        typeof answer.answer !== "string" || !answer.answer.trim() ||
        /Traceback \(most recent|[a-z]:[\\/]|\\\\[^\s]+\\|(?:^|\s)\/(?:home|Users|tmp|var|mnt|workspace|storage|backend|models|checkpoints)\//i.test(answer.answer) ||
        !Array.isArray(answer.draft_sources) || answer.draft_sources.some((source) => {
          const step = context.steps.find((row) => row.step === source.step_number);
          return source.step_number == null ? source.start_time != null || source.end_time != null :
            !step || source.start_time !== step.start || source.end_time !== step.end;
        })) throw new Error("Invalid advisory response");
    return { answer: answer.answer, draft_sources: answer.draft_sources };
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(assistantMessage(error), error.status);
  }
}

// Unload only a model owned by the assistant. This never loads a model or asks a question.
export async function releaseAssistant(signal) {
  try { return await request("/assistant/release", { method: "POST", signal, timeout: 30000 }); }
  catch (error) {
    if (error.name === "AbortError") throw error;
    const failure = new ApiError("The AI Assistant is still finishing or releasing memory. Wait a moment and try again.", error.status);
    failure.assistantRelease = true;
    throw failure;
  }
}
