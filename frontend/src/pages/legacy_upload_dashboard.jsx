import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { uploadVideo, getVideo } from "../api/videos";
import { createJob, retryJob } from "../api/jobs";
import { health } from "../api/client";
import { releaseAssistant } from "../api/assistant";
import PipelineBadge, { pipelineVerified } from "../components/pipeline_badge";
import { useJob } from "../hooks/use_job";
import { isActiveJob, time } from "../utils/format";
import VideoUploader from "../components/video_uploader";
import ProcessingProgress from "../components/processing_progress";
import CompactProgress from "../components/compact_progress";
import {
  Icon,
  LoadingState,
  ErrorMessage,
  StatusBadge,
} from "../components/common";
function remembered() {
  try {
    return JSON.parse(sessionStorage.getItem("fyp_upload") || "{}");
  } catch {
    return {};
  }
}
export default function LegacyUploadDashboard() {
  const [params, setParams] = useSearchParams();
  const [initial] = useState(remembered);
  const [file, setFile] = useState(null),
    [video, setVideo] = useState(null),
    [videoId, setVideoId] = useState(initial.videoId || null),
    [jobId, setJobId] = useState(params.get("job") || initial.jobId || null);
  const [busy, setBusy] = useState(""),
    [error, setError] = useState("");
  const { job, error: jobError, refresh } = useJob(jobId);
  const [pipeline, setPipeline] = useState(null);
  const verified = pipelineVerified(pipeline);
  useEffect(() => {
    const controller = new AbortController();
    async function check() {
      setPipeline(null);
      try {
        const status = await health(controller.signal);
        if (!controller.signal.aborted) setPipeline(status);
      } catch {
        if (!controller.signal.aborted) setPipeline(null);
      }
    }
    check();
    window.addEventListener("focus", check);
    const timer = window.setInterval(check, 30000);
    return () => {
      controller.abort();
      window.removeEventListener("focus", check);
      window.clearInterval(timer);
    };
  }, []);
  const active = Boolean(jobId && (!job || isActiveJob(job)));
  useEffect(() => {
    try {
      sessionStorage.setItem("fyp_upload", JSON.stringify({ videoId, jobId }));
    } catch {
      /* session storage is optional */
    }
  }, [videoId, jobId]);
  useEffect(() => {
    const controller = new AbortController();
    const id = job?.video_id || videoId;
    if (id)
      getVideo(id, controller.signal)
        .then((value) => {
          setVideo(value);
        })
        .catch((err) => {
          if (!controller.signal.aborted) setError(err.message);
        });
    return () => controller.abort();
  }, [videoId, job?.video_id, job?.status]);
  function clearCompletedView() {
    setJobId(null);
    setVideoId(null);
    setVideo(null);
    setError("");
    setParams({});
  }
  async function upload() {
    setBusy("upload");
    setError("");
    try {
      const value = await uploadVideo(file);
      setVideo(value);
      setVideoId(value.id);
      setJobId(null);
      setFile(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }
  async function start() {
    if (!verified) return;
    setBusy("start");
    setError("");
    try {
      // Recheck immediately before submission. A changed identity needs another
      // explicit click after the updated badge is visible.
      const current = await health().catch((err) => { setPipeline(null); throw err; });
      setPipeline(current);
      if (!pipelineVerified(current) || current.active_pipeline !== pipeline.active_pipeline)
        throw new Error("Pipeline identity could not be confirmed or changed. Check the Active Pipeline indicator before starting.");
      await releaseAssistant();
      const value = await createJob(video.id);
      setJobId(value.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }
  async function resume() {
    setBusy("resume"); setError("");
    try { await releaseAssistant(); await retryJob(job.id); refresh(); }
    catch (err) { setError(err.message); }
    finally { setBusy(""); }
  }
  return (
    <>
      <header className="page-intro legacy-intro">
        <span className="eyebrow">Saved-job workflow</span>
        <h1>Saved processing jobs</h1>
        <p>Upload a source, start processing, or resume a saved job from its existing progress.</p>
      </header>
      <div className="dashboard-grid">
        <div className="main-column">
          <VideoUploader
            uploaded={!!video}
            file={file}
            onSelect={setFile}
            onUpload={upload}
            busy={busy === "upload"}
            disabled={active || busy === "start"}
          />
          <div className="card pipeline-status">
            <div className="pipeline-heading"><Icon name="info" size={18} /><h2>Pipeline status</h2><span className="quiet-tag">Read-only</span></div>
            <PipelineBadge active generation={verified ? pipeline.active_pipeline : null} mode={pipeline?.pipeline_mode} />
            <p className="quiet-note">{verified ? "This is the pipeline that will process your next video." : "Connect to the backend to verify the pipeline before starting."}</p>
          </div>
          {error && <ErrorMessage>{error}</ErrorMessage>}
          {video && (
            <section className="card">
              <div className="section-heading">
                <div><span className="eyebrow">02 / VIDEO INFORMATION</span><h2>Source video</h2></div>
                <StatusBadge status={job?.status || video.status} />
              </div>
              <h3 className="filename">{video.original_filename}</h3>
              <small className="record-id">Video ID: {video.id}</small>
              <dl className="video-metadata">
                <div>
                  <dt>Duration</dt>
                  <dd>{time(video.duration_seconds)}</dd>
                </div>
                <div>
                  <dt>Resolution</dt>
                  <dd>
                    {video.width && video.height
                      ? `${video.width} × ${video.height}`
                      : "Available after analysis"}
                  </dd>
                </div>
                <div>
                  <dt>Frame rate</dt>
                  <dd>
                    {video.fps
                      ? `${Number(video.fps).toFixed(2)} FPS`
                      : "Available after analysis"}
                  </dd>
                </div>
                <div>
                  <dt>Frames</dt>
                  <dd>{video.total_frames ?? "Available after analysis"}</dd>
                </div>
              </dl>
              {!jobId && (
                <button
                  className="button primary"
                  disabled={!!busy || !verified}
                  onClick={start}
                >
                  {busy === "start" ? "Starting…" : "Start processing"}
                  <Icon name="arrow" size={17} />
                </button>
              )}
            </section>
          )}
        </div>
        <div className="main-column legacy-processing">
          {jobError && (
            <ErrorMessage onRetry={refresh}>{jobError}</ErrorMessage>
          )}
          {jobId && !job && !jobError && (
            <LoadingState label="Loading processing job…" />
          )}
          {busy === "start" && <CompactProgress label="Starting processing" status="Checking service and submitting the saved job…" />}
          {videoId && !video && !error && <CompactProgress key={videoId} label="Loading source video" status="Restoring saved video information…" />}
          {!jobId && <section className="card legacy-empty"><h2>Processing</h2><span className="empty-icon"><Icon name="workflow" size={25} /></span><h3>No job yet</h3><p>Start processing after uploading a source video.</p></section>}
          {job && <ProcessingProgress job={job} onResume={resume} resuming={busy === "resume"} />}{" "}
          {job && !isActiveJob(job) && (
            <button className="button secondary" onClick={clearCompletedView}>
              Start another video
            </button>
          )}
        </div>
      </div>
    </>
  );
}
