import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import TeacherPage from "./TeacherPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("teacher competition classifier preview", () => {
  it("submits to the separate preview endpoint and labels its output experimental", async () => {
    localStorage.setItem("mathmitra_token", "teacher-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const body = url === "/api/v1/teacher/classes"
        ? []
        : url === "/api/v1/teacher/interventions"
          ? []
          : {
              predicted_root_code: "ALG-04",
              status: "experimental_unverified_labels",
              notice: "Experimental preview only; not persisted.",
            };
      return { ok: true, json: async () => body } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <MemoryRouter>
        <TeacherPage />
      </MemoryRouter>,
    );

    await screen.findByRole("heading", {
      name: "Competition classifier (separate experiment)",
    });
    fireEvent.change(screen.getByLabelText("Grade"), { target: { value: "8" } });
    fireEvent.change(screen.getByLabelText("Topic"), { target: { value: "Algebra" } });
    fireEvent.change(screen.getByLabelText("Question text"), {
      target: { value: "Solve 2x = 8." },
    });
    fireEvent.change(screen.getByLabelText("Student work (transcribed)"), {
      target: { value: "2x = 8, so x = 6." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Preview experimental code" }));

    expect(await screen.findByText("ALG-04")).toBeInTheDocument();
    expect(screen.getByText(/Experimental preview only/)).toBeInTheDocument();
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        expect.objectContaining({
          method: "POST",
          headers: expect.objectContaining({
            Authorization: "Bearer teacher-token",
          }),
          body: JSON.stringify({
            grade: "8",
            topic_name: "Algebra",
            question_text: "Solve 2x = 8.",
            transcription_steps: "2x = 8, so x = 6.",
          }),
        }),
      );
    });
  });
});
