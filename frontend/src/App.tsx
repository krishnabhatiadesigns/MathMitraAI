import { lazy, Suspense, useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import HomePage from "./pages/HomePage";

const LearningPage = lazy(() => import("./pages/LearningPage"));
const TeacherPage = lazy(() => import("./pages/TeacherPage"));

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(
    () => (localStorage.getItem("mathmitra_theme") as "light" | "dark") || "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("mathmitra_theme", theme);
  }, [theme]);
  return (
    <BrowserRouter>
      <a className="skip-link" href="#main-content">Skip to main content</a>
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
          path="/teacher"
          element={
            <Suspense fallback={<p className="workspace-loading">Loading teacher workspace...</p>}>
              <TeacherPage />
            </Suspense>
          }
        />
        <Route path="*" element={<HomePage />} />
      </Routes>
    </BrowserRouter>
  );
}
