import { useRef, useState } from "react";
import CompactProgress from "./compact_progress";
import { Icon, ErrorMessage } from "./common";
import { fileSize, videoError } from "../utils/format";
export default function VideoUploader({
  file,
  onSelect,
  onUpload,
  busy,
  disabled,
  uploaded = false,
  lockedVideo = null,
  fixedLayout = false,
  uploadError = "",
  resetAction,
}) {
  const input = useRef(null),
    [dragging, setDragging] = useState(false),
    [error, setError] = useState("");
  function choose(files) {
    if (busy || disabled || lockedVideo) return;
    if (files.length !== 1) {
      setError("Choose one video at a time.");
      return;
    }
    const value = files[0];
    const issue = videoError(value);
    setError(issue);
    if (!issue) onSelect(value);
  }
  const heading = <div className="workflow-heading"><Icon name={lockedVideo || uploaded ? "check" : "video"} className={lockedVideo || uploaded ? "complete" : undefined} size={18} /><h2 id="upload-heading">Upload an instructional video</h2></div>;
  const locked = lockedVideo && <div className="uploaded-video-lock" role="status">
        <span className="upload-lock-icon"><Icon name="check" size={20} /></span>
        <div><strong>Video uploaded</strong><p className="locked-video-filename">{lockedVideo.filename}</p>
          <span className="badge">One video per workflow</span>
          <p className="quiet-note">This video is locked to the current procedure.<br />Start a new video to upload another one.</p>
        </div>
      </div>;
  const dropHandlers = {
    onDragOver(event) {
      event.preventDefault();
      if (!busy && !disabled) setDragging(true);
    },
    onDragLeave() { setDragging(false); },
    onDrop(event) {
      event.preventDefault();
      setDragging(false);
      choose(event.dataTransfer.files);
    },
  };
  const emptyPrompt = <>
        <span className="upload-symbol">
          <Icon name="upload" size={22} />
        </span>
        <h3>Drop your instructional video here</h3>
        <p>or browse to select a file from your device</p>
  </>;
  const picker = <>
        <button
          className="button secondary"
          type="button"
          disabled={busy || disabled}
          onClick={() => {
            input.current.value = "";
            input.current.click();
          }}
        >
          <Icon name="folder" size={15} />{file ? "Select another file" : "Browse files"}
        </button>
        <input
          ref={input}
          type="file"
          className="sr-only"
          tabIndex={-1}
          accept=".mp4,.mov,.mkv,.avi,.webm,.m4v"
          aria-label="Choose video"
          onChange={(event) => {
            if (event.target.files.length) choose(event.target.files);
          }}
        />
  </>;
  const support = <div className="file-support">{["MP4", "MOV", "MKV", "AVI", "WEBM", "M4V"].map((format) => <span key={format}>{format}</span>)}<small>· up to 512 MiB</small></div>;
  const dropzone = <div className={`drop-zone ${dragging ? "dragging" : ""}`} {...dropHandlers}>
    {emptyPrompt}{picker}{support}
  </div>;
  const selected = file && (
        <div className="selected-file">
          <span className="file-icon">
            <Icon name="document" />
          </span>
          <div>
            <strong>{file.name}</strong>
            <span>{fileSize(file.size)} · Ready to upload</span>
          </div>
        </div>
  );
  const selectionError = error && <ErrorMessage>{error}</ErrorMessage>;
  const footer = <div className="upload-bottom">
        <p>The original video is retained as source evidence.</p>
        {!lockedVideo && <button
          className="button primary"
          disabled={!file || busy || disabled}
          onClick={onUpload}
        >
          {busy ? "Uploading video…" : "Upload video"}
          <Icon name="arrow" size={17} />
        </button>}
      </div>;
  const progress = busy && <CompactProgress label="Uploading video" status={`Uploading ${file?.name || "video"} and validating the response…`} />;
  return (
    <section className={`card upload-card ${fixedLayout ? "automated-upload-card" : ""} ${uploaded && !file ? "upload-complete" : ""} ${file && !fixedLayout ? "local-file-selected" : ""}`} aria-labelledby="upload-heading">
      {heading}
      {fixedLayout ? <>
        <div className={`upload-state-panel ${lockedVideo ? " is-locked" : file ? " is-selected" : " drop-zone"}${!lockedVideo && dragging ? " dragging" : ""}`}
          role="group" aria-label="Video upload details" tabIndex={0} {...(lockedVideo ? {} : dropHandlers)}>
          {lockedVideo ? <div className="uploaded-video-panel" role="status">
            <div className="locked-video-content">
              <span className="upload-lock-icon"><Icon name="check" size={21} /></span>
              <div><h3>Video uploaded</h3><p className="locked-video-filename">{lockedVideo.filename}</p>
                <div className="badge-row"><span className="badge"><Icon name="lock" size={13} />One video per workflow</span></div>
              </div>
            </div>
            <div className="locked-video-actions"><p className="quiet-note">This video is locked to the current procedure. Start a new video to upload another one. Saved procedures are kept.</p>{resetAction}</div>
          </div> : <div className="upload-panel-content">
            {file ? selected : emptyPrompt}{picker}{!file && support}{selectionError}
            {uploadError && <ErrorMessage onRetry={disabled || busy || !file ? undefined : onUpload}>{uploadError}</ErrorMessage>}
            {progress}
          </div>}
        </div>
        {!lockedVideo && footer}
      </> : <>
        {lockedVideo ? locked : <>{dropzone}{selected}{selectionError}{footer}</>}
        {progress}
      </>}
    </section>
  );
}
