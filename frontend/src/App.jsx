import { Route, Routes, Link, useLocation } from "react-router-dom";
import { Component, useEffect, useState } from "react";
import Navbar from "./components/navbar";
import UploadDashboard from "./pages/upload_dashboard";
import ProcedureReviewer from "./pages/procedure_reviewer";
import ProcedureLibrary from "./pages/procedure_library";
import AssistantPage from "./pages/assistant_page";
import ProcedurePreview from "./pages/procedure_preview";
import { EmptyState } from "./components/common";
import { AutomatedWorkflowProvider } from "./state/automated_workflow";
class ErrorBoundary extends Component {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? (
      <div className="card empty-state" role="alert">
        <h1>Something interrupted this page</h1>
        <p>Your saved procedure and evidence have not been changed.</p>
        <button
          className="button primary"
          onClick={() => window.location.reload()}
        >
          Reload page
        </button>
      </div>
    ) : (
      this.props.children
    );
  }
}
export default function App() {
  return <AutomatedWorkflowProvider><ApplicationRoutes /></AutomatedWorkflowProvider>;
}
function ApplicationRoutes() {
  const location = useLocation();
  const [navigationOpen, setNavigationOpen] = useState(false);
  useEffect(() => {
    if (!location.hash) window.scrollTo(0, 0);
    document.title =
      location.pathname === "/"
        ? "Upload · Actionix"
        : location.pathname === "/procedure-preview"
          ? "Generated Procedure · Actionix"
        : location.pathname === "/procedures"
          ? "Procedures · Actionix"
          : location.pathname === "/assistant"
            ? "AI Assistant · Actionix"
            : location.pathname.startsWith("/procedures/") ? "Review · Actionix" : "Page not found · Actionix";
  }, [location.pathname]);
  useEffect(() => {
    function preventFileNavigation(event) {
      if (event.dataTransfer?.types?.includes("Files")) event.preventDefault();
    }
    window.addEventListener("dragover", preventFileNavigation);
    window.addEventListener("drop", preventFileNavigation);
    return () => {
      window.removeEventListener("dragover", preventFileNavigation);
      window.removeEventListener("drop", preventFileNavigation);
    };
  }, []);
  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>
      <Navbar mobileOpen={navigationOpen} setMobileOpen={setNavigationOpen} />
      <div className="app-main">
      <main id="main-content" className="page-shell" tabIndex={-1}>
        <ErrorBoundary key={location.pathname}>
          <div className="actionix-page">
          <Routes>
            <Route path="/" element={<UploadDashboard />} />
            <Route path="/procedure-preview" element={<ProcedurePreview />} />
            <Route path="/procedures" element={<ProcedureLibrary />} />
            <Route path="/assistant" element={<AssistantPage />} />
            <Route
              path="/procedures/:procedureId"
              element={<ProcedureReviewer />}
            />
            <Route
              path="*"
              element={
                <EmptyState title="Page not found">
                  <Link className="text-link" to="/">
                    Go to Upload
                  </Link>
                </EmptyState>
              }
            />
          </Routes>
          </div>
        </ErrorBoundary>
      </main>
      </div>
    </div>
  );
}
