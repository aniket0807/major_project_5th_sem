import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import { Menu, X } from "lucide-react";
import Dashboard from "./pages/Dashboard";
import PatientTesting from "./pages/PatientTesting";
import MissingModalityAnalysis from "./pages/MissingModalityAnalysis";
import ModelEvaluation from "./pages/ModelEvaluation";
import ExplainableAI from "./pages/ExplainableAI";
import AboutModel from "./pages/AboutModel";
import { getHealth } from "./services/api";

const navItems = [
  { to: "/", label: "Overview" },
  { to: "/testing", label: "Patient testing" },
  { to: "/missing-modality", label: "Missing-modality" },
  { to: "/xai", label: "Explainable AI" },
  { to: "/evaluation", label: "Evaluation" },
  { to: "/about", label: "About" },
];

export default function App() {
  const [apiOnline, setApiOnline] = useState(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    getHealth()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-[#f9fafb] text-[#111111]">
        <header className="sticky top-0 z-30 bg-white border-b border-[#e8e8e8]">
          <div className="w-full px-6 lg:px-8 h-12 flex items-center justify-between gap-6">
            <div className="flex items-center gap-6">
              <NavLink to="/" className="flex items-center gap-2 shrink-0 text-[#111111]">
                <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                  <rect x="1.5" y="1.5" width="6" height="6" rx="1" stroke="#1d1f20" strokeWidth="1.5" />
                  <rect x="10.5" y="1.5" width="6" height="6" rx="1" stroke="#1d5fbf" strokeWidth="1.5" />
                  <rect x="1.5" y="10.5" width="6" height="6" rx="1" stroke="#1d1f20" strokeWidth="1.5" />
                  <rect x="10.5" y="10.5" width="6" height="6" rx="1" fill="#1d1f20" />
                </svg>
                <span className="font-semibold tracking-tight text-sm">MAMF-Net</span>
              </NavLink>

              <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
                {navItems.map((n) => (
                  <NavLink
                    key={n.to}
                    to={n.to}
                    end={n.to === "/"}
                    className={({ isActive }) =>
                      `px-2.5 py-1 rounded-md text-sm transition-colors duration-150 ${
                        isActive
                          ? "bg-[#eeeeee] text-[#111111] font-medium"
                          : "text-[#5f6368] hover:text-[#111111]"
                      }`
                    }
                  >
                    {n.label}
                  </NavLink>
                ))}
              </nav>
            </div>

            <div className="flex items-center gap-3">
              <div
                className="hidden sm:inline-flex items-center gap-1.5 text-xs text-[#5f6368]"
                title="FastAPI Backend Status"
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    apiOnline === true
                      ? "bg-[#247b50]"
                      : apiOnline === false
                      ? "bg-[#c4242a]"
                      : "bg-[#9ca3af]"
                  }`}
                />
                <span>
                  {apiOnline === true ? "Inference ready" : apiOnline === false ? "API offline" : "Checking API"}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setMobileOpen((v) => !v)}
                className="md:hidden p-1.5 rounded-md text-[#5f6368] hover:text-[#111111] hover:bg-[#eeeeee]"
                aria-label="Toggle navigation menu"
                aria-expanded={mobileOpen}
              >
                {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {mobileOpen && (
            <nav aria-label="Mobile" className="md:hidden border-t border-[#e8e8e8] bg-white px-6 py-3 space-y-1">
              {navItems.map((n) => (
                <NavLink
                  key={n.to}
                  to={n.to}
                  end={n.to === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `block px-3 py-2 rounded-md text-sm transition-colors ${
                      isActive ? "bg-[#eeeeee] text-[#111111] font-medium" : "text-[#5f6368] hover:text-[#111111]"
                    }`
                  }
                >
                  {n.label}
                </NavLink>
              ))}
            </nav>
          )}
        </header>

        <main className="flex-1 w-full px-6 lg:px-8 py-6">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/testing" element={<PatientTesting />} />
            <Route path="/missing-modality" element={<MissingModalityAnalysis />} />
            <Route path="/xai" element={<ExplainableAI />} />
            <Route path="/evaluation" element={<ModelEvaluation />} />
            <Route path="/about" element={<AboutModel />} />
          </Routes>
        </main>

        <footer className="border-t border-[#e8e8e8] bg-white py-3.5 px-6 lg:px-8 text-xs text-[#5f6368]">
          <div className="w-full flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
            <span>MAMF-Net · Missing-Modality-Aware Multimodal Cancer Classification</span>
            <span>TCGA Cohorts: BRCA · HNSC · LGG · THCA</span>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  );
}
