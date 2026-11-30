import { Link, useLocation } from "react-router-dom";
import { useCallback, useEffect, useRef, useState } from "react";
import { health } from "../api/client";
import { useAutomatedWorkflow } from "../state/automated_workflow";
import { Icon } from "./common";

const destinations = [
  { to: "/", label: "Upload", icon: "upload" },
  { to: "/procedures", label: "Procedures", icon: "library" },
  { to: "/assistant", label: "AI Assistant", icon: "chat" },
];

function activeIndex(pathname) {
  if (pathname === "/" || pathname === "/procedure-preview") return 0;
  if (pathname === "/procedures" || pathname.startsWith("/procedures/")) return 1;
  if (pathname === "/assistant") return 2;
  return -1;
}

function Brand({ onClick }) {
  return <Link className="brand" to="/" aria-label="Actionix home" onClick={onClick}>
    <img className="brand-mark" src="/favicon.svg" alt="" />
    <strong>Actionix</strong>
  </Link>;
}

function CurrentVideo() {
  const { video, draft, busy, generationProgress, generationError, savedDraft } = useAutomatedWorkflow();
  if (!video) return null;
  const generating = busy === "generate";
  const status = generating
    ? "Generating · " + (generationProgress?.progress_percent ?? 0) + "%"
    : draft ? draft.steps.length + " " + (draft.steps.length === 1 ? "step" : "steps") + " · " + ({
      saved: "Saved Draft", saving: "Saving…", deleted: "Removed",
    }[savedDraft?.status] || "Not saved") : generationError ? "Generation failed" : "Uploaded · ready to generate";
  const tone = generating ? "working" : savedDraft?.status === "saved" ? "saved" : generationError ? "failed" : draft ? "draft" : "uploaded";
  return <section className="workspace-video" aria-label="Current video">
    <p className="eyebrow">Current video</p>
    <p className="workspace-filename" title={video.filename}>{video.filename}</p>
    <p className={"workspace-video-status " + tone}><span className="status-dot" aria-hidden="true" />{status}</p>
    {draft && <Link className="text-link workspace-draft-link" to="/procedure-preview" aria-label="View generated procedure for current video">View generated procedure <Icon name="external" size={14} /></Link>}
  </section>;
}

export default function Navbar({ mobileOpen, setMobileOpen }) {
  const [connection, setConnection] = useState("checking");
  const [mobile, setMobile] = useState(() => window.matchMedia?.("(max-width: 700px)").matches || false);
  const location = useLocation(), panel = useRef(null), header = useRef(null), request = useRef(null);
  const active = activeIndex(location.pathname);
  const close = useCallback(() => {
    setMobileOpen(false);
    document.getElementById("open-navigation")?.focus();
  }, [setMobileOpen]);
  const checkConnection = useCallback(() => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setConnection("checking");
    health(controller.signal).then((value) => {
      if (!controller.signal.aborted) setConnection(value.database === "ok" ? "connected" : "offline");
    }).catch(() => {
      if (!controller.signal.aborted) setConnection("offline");
    });
  }, []);

  useEffect(() => {
    const query = window.matchMedia?.("(max-width: 700px)");
    const change = () => { setMobile(query.matches); setMobileOpen(false); };
    query?.addEventListener("change", change);
    return () => query?.removeEventListener("change", change);
  }, [setMobileOpen]);
  useEffect(() => { setMobileOpen(false); }, [location.pathname, location.search, setMobileOpen]);
  useEffect(() => {
    if (!mobile || !mobileOpen) return;
    (panel.current?.querySelector("a[aria-current=page]") || panel.current?.querySelector("a"))?.focus();
    const onKey = (event) => { if (event.key === "Escape") close(); };
    const onPointer = (event) => { if (!header.current?.contains(event.target)) setMobileOpen(false); };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointer);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointer);
    };
  }, [mobile, mobileOpen, close, setMobileOpen]);
  useEffect(() => {
    checkConnection();
    return () => request.current?.abort();
  }, [checkConnection]);

  return <>
    <header className="workspace-header" ref={header} onBlur={(event) => {
      if (mobileOpen && !event.currentTarget.contains(event.relatedTarget)) setMobileOpen(false);
    }}>
      <div className="workspace-topbar">
        <Brand onClick={mobileOpen ? close : undefined} />
        <button id="open-navigation" className="icon-button mobile-menu"
          aria-label={mobileOpen ? "Close navigation" : "Open navigation"}
          aria-controls="workspace-navigation" aria-expanded={mobileOpen}
          onClick={() => setMobileOpen(!mobileOpen)}>
          <span className="mobile-section">{destinations[active]?.label || "Menu"}</span>
          <Icon name={mobileOpen ? "close" : "menu"} size={20} />
        </button>
        <nav id="workspace-navigation" ref={panel} aria-label="Main navigation"
          className={"workspace-navigation" + (mobileOpen ? " navigation-open" : "")}
          inert={mobile && !mobileOpen}>
          <div className="nav-list">
            {destinations.map(({ to, label, icon }, index) => <Link key={to} to={to}
              className={active === index ? "active" : undefined} aria-current={active === index ? "page" : undefined}
              onClick={mobileOpen ? close : undefined}>
              <Icon name={icon} size={18} />{label}
              {active === index && <span className="nav-indicator" aria-hidden="true" />}
            </Link>)}
          </div>
        </nav>
      </div>
    </header>
    <CurrentVideo />
    {connection === "offline" ? <div className="workspace-connection connection offline" role="alert">
      <strong><Icon name="offline" size={16} /> Can’t reach Actionix</strong>
      <p>Uploads, saving and exports may fail until the connection returns.</p>
      <button type="button" className="text-link" onClick={checkConnection}><Icon name="refresh" size={14} /> Retry connection</button>
    </div> : <span className="sr-only" role="status">{connection === "connected" ? "Backend connected" : "Checking connection"}</span>}
  </>;
}
