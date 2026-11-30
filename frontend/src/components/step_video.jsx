import { useEffect, useRef, useState } from "react";
import { apiUrl } from "../api/client";
import { draftTime } from "../utils/draft_time";
import { Icon } from "./common";
import { useStepThumbnail } from "./step_thumbnail";

// Only the player most recently requested by the user may start or keep playing.
let active = null;

export default function StepVideo({ videoId, start, end }) {
  const media = useRef(null);
  const surface = useRef(null);
  const token = useRef({});
  const pending = useRef(null);
  const animation = useRef(0);
  const live = useRef(false);
  const [initialized, setInitialized] = useState(false);
  const [mode, setMode] = useState("idle");
  const [position, setPosition] = useState(0);
  const [brokenPoster, setBrokenPoster] = useState(null);
  const valid = !!videoId && Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start;
  const duration = valid ? end - start : 0;
  const source = `/videos/${encodeURIComponent(videoId)}`;
  const mediaUrl = apiUrl(`${source}/media`);
  const interval = valid ? apiUrl(`${source}/thumbnail?${new URLSearchParams({ start, end })}`) : null;
  const thumbnail = useStepThumbnail(surface, interval);
  const poster = thumbnail.poster !== brokenPoster ? thumbnail.poster : undefined;

  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      pending.current = null;
      cancelAnimationFrame(animation.current);
      if (active?.token === token.current) active = null;
    };
  }, []);

  useEffect(() => {
    const video = media.current;
    return () => video?.pause();
  }, [initialized]);

  function stop(next = "paused") {
    pending.current = null;
    cancelAnimationFrame(animation.current);
    media.current?.pause();
    if (live.current) setMode(next);
  }
  function observe(video) {
    const time = video.currentTime;
    const stopTime = Math.min(end, video.duration);
    if (time >= stopTime) {
      stop("ended");
      if (time > stopTime) video.currentTime = stopTime;
      setPosition(Math.max(0, stopTime - start));
      return;
    }
    if (time < start && !video.seeking) video.currentTime = start;
    setPosition(Math.max(0, time - start));
  }
  function follow() {
    const video = media.current;
    if (!video || video.paused || !live.current) return;
    observe(video);
    if (!video.paused) animation.current = requestAnimationFrame(follow);
  }
  function startPlayback(video) {
    const command = pending.current;
    if (!command || command.started || active?.token !== token.current || video.seeking) return;
    command.started = true;
    Promise.resolve(video.play()).then(() => {
      if (!live.current || active?.token !== token.current || pending.current !== command) return;
      pending.current = null;
      setMode("playing");
      cancelAnimationFrame(animation.current);
      animation.current = requestAnimationFrame(follow);
    }).catch((error) => {
      if (!live.current || pending.current !== command) return;
      pending.current = null;
      setMode(error.name === "NotAllowedError" ? "paused" : "unsupported");
    });
  }
  function prepare(video) {
    if (!pending.current || active?.token !== token.current) return;
    if (!Number.isFinite(video.duration) || video.duration <= start || video.duration < end - .001) {
      stop("unavailable");
      return;
    }
    const reset = pending.current.replay || video.currentTime < start || video.currentTime >= end;
    if (reset && video.currentTime !== start) {
      video.currentTime = start;
    }
    startPlayback(video);
  }
  function play(replay = false) {
    if (active?.token !== token.current) active?.stop();
    active = { token: token.current, stop };
    pending.current = { replay };
    setMode("loading");
    setInitialized(true);
    if (media.current?.readyState >= 1) prepare(media.current);
  }
  function seek(video, time) {
    const next = Math.min(end, video.duration, Math.max(start, time));
    if (Number.isFinite(next) && video.currentTime !== next) video.currentTime = next;
    if (Number.isFinite(next)) setPosition(next - start);
  }

  async function reportMediaError(video) {
    const code = video.error?.code;
    stop("unavailable");
    if (code !== 3 && code !== 4) return;
    // The native error code can mean either unsupported codecs or a missing
    // file. Confirm availability only on this error path.
    try {
      const response = await fetch(mediaUrl, { method: "HEAD", signal: AbortSignal.timeout(5000) });
      if (live.current && (response.ok || response.status === 415)) setMode("unsupported");
    } catch { /* Keep the unavailable fallback. */ }
  }

  const unavailable = !valid || mode === "unavailable" || mode === "unsupported";
  const mediaNotice = mode === "unsupported" ? "Video preview unavailable for this format." : "Video unavailable.";
  let thumbnailNotice = "Source video thumbnail unavailable.";
  if (thumbnail.status === "idle" || thumbnail.status === "loading") thumbnailNotice = "Loading source frame…";
  if (thumbnail.status === "missing") thumbnailNotice = "Source video unavailable.";
  return <div className="step-video" aria-label="Source video segment" role="group">
    <div className="step-video-heading"><strong><Icon name="video" size={15} />Source video segment</strong>
      {valid && <span>{draftTime(start)} – {draftTime(end)} · {draftTime(duration)}</span>}
    </div>
    <div className="step-video-surface" ref={surface}>
      {initialized && !unavailable ? <video ref={media}
        src={mediaUrl} poster={poster}
        preload="metadata" playsInline disablePictureInPicture aria-label="Source video"
        onLoadedMetadata={(event) => prepare(event.currentTarget)}
        onSeeked={(event) => startPlayback(event.currentTarget)}
        onSeeking={(event) => seek(event.currentTarget, event.currentTarget.currentTime)}
        onTimeUpdate={(event) => { if (event.currentTarget.readyState >= 1) observe(event.currentTarget); }}
        onPlay={(event) => { if (active?.token !== token.current) event.currentTarget.pause(); }}
        onPause={() => { if (!pending.current) setMode((current) => current === "playing" ? "paused" : current); }}
        onEnded={() => stop("ended")}
        onError={(event) => reportMediaError(event.currentTarget)} /> :
        poster ? <img src={poster} alt="Source frame from this step’s interval" decoding="async"
          onError={() => setBrokenPoster(poster)} /> :
        <p role="status"><Icon name="video" size={20} />{unavailable ? mediaNotice : thumbnailNotice}</p>}
      {poster && !initialized && !unavailable && <button type="button" className="poster-play" onClick={() => play()}
        aria-label="Play source footage"><span><Icon name="play" size={22} /></span></button>}
    </div>
    {unavailable && poster && <p className="quiet-note" role="status">{mediaNotice}</p>}
    {!unavailable && <div className="step-video-controls">
      {mode === "loading" || mode === "playing" ?
        <button type="button" className="button small secondary" onClick={() => stop()}><Icon name="pause" size={15} />Pause</button> :
        <button type="button" className="button small media-primary" onClick={() => play()}><Icon name="play" size={15} />Play step</button>}
      {initialized && <button type="button" className="button small tertiary" onClick={() => play(true)}><Icon name="refresh" size={14} />Replay</button>}
      {initialized && <input type="range" aria-label="Seek within step" min="0" max={duration} step="any"
        value={Math.min(duration, position)} disabled={mode === "loading" || !media.current?.readyState}
        onChange={(event) => { if (media.current) seek(media.current, start + Number(event.target.value)); }} />}
      <span>{draftTime(position)} / {draftTime(duration)}</span>
      {mode === "loading" && <span className="quiet-note" role="status">Loading source video…</span>}
    </div>}
  </div>;
}
