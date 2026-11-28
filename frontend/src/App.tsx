import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import HomePage from "./pages/HomePage";

const LearningPage = lazy(() => import("./pages/LearningPage"));
const TeacherPage = lazy(() => import("./pages/TeacherPage"));

export default function App() {
  return (
    <BrowserRouter>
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
