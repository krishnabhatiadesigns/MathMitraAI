import { lazy, Suspense, useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import HomePage from "./pages/HomePage";
import { LanguageProvider, LanguageSwitcher } from "./LanguageContext";

const LearningPage = lazy(() => import("./pages/LearningPage"));
const CurriculumPage = lazy(() => import("./pages/CurriculumPage"));
const TeacherPage = lazy(() => import("./pages/TeacherPage"));
const TestScoresPage = lazy(() => import("./pages/TestScoresPage"));
const BugBankPage = lazy(() => import("./pages/BugBankPage"));

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(
    () => (localStorage.getItem("mathmitra_theme") as "light" | "dark") || "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("mathmitra_theme", theme);
  }, [theme]);
  return (
    <LanguageProvider>
      <BrowserRouter>
        <a className="skip-link" href="#main-content">Skip to main content</a>
        <LanguageSwitcher />
        <button
          type="button"
          className="theme-toggle"
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
          onClick={() => setTheme((current) => current === "light" ? "dark" : "light")}
        >
          {theme === "light" ? "Dark" : "Light"}
        </button>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route
            path="/learn"
            element={
              <Suspense fallback={<p className="workspace-loading">Loading learning workspace...</p>}>
                <LearningPage />
              </Suspense>
            }
          />
          <Route
            path="/curriculum"
            element={
              <Suspense fallback={<p className="workspace-loading">Loading curriculum...</p>}>
                <CurriculumPage />
              </Suspense>
            }
          />
          <Route
            path="/teacher"
            element={
              <Suspense fallback={<p className="workspace-loading">Loading teacher workspace...</p>}>
                <TeacherPage />
              </Suspense>
            }
          />
          <Route
            path="/scores"
            element={
              <Suspense fallback={<p className="workspace-loading">Loading your scores...</p>}>
                <TestScoresPage />
              </Suspense>
            }
          />
          <Route
            path="/bug-bank"
            element={
              <Suspense fallback={<p className="workspace-loading">Loading your Bug Bank...</p>}>
                <BugBankPage />
              </Suspense>
            }
          />
          <Route path="*" element={<HomePage />} />
        </Routes>
      </BrowserRouter>
    </LanguageProvider>
  );
}
