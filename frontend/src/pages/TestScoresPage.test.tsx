import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import TestScoresPage from "./TestScoresPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("TestScoresPage", () => {
  it("shows original answers and saves a revision as a separate attempt", async () => {
    localStorage.setItem("mathmitra_token", "student-token");
    const original = {
      assessment_id: "original-1",
      concept_id: "adding-unlike-fractions",
      concept_name: "Adding unlike fractions",
      attempted_at: "2026-01-01T10:00:00Z",
      correct: 0,
      total: 1,
      score_percent: 0,
      mastery_band: "needs_foundation",
      revision_of_id: null,
      questions: [
        {
          question_id: "frac-004",
          prompt: "Add 1/2 and 1/3.",
          submitted_answer: "2/5",
          working_text: null,
          working_uploads: [],
          correct_answer: "5/6",
          explanation: "Use a common denominator.",
          correct: false,
          confidence: 4,
          error_category: "added_numerators_and_denominators",
          difficulty: "foundation",
          is_prerequisite: false,
        },
      ],
    };
    const revisionRecord = {
      ...original,
      assessment_id: "revision-1",
      correct: 1,
      score_percent: 100,
      mastery_band: "secure",
      revision_of_id: "original-1",
      questions: [{ ...original.questions[0], submitted_answer: "5/6", correct: true }],
    };
    let historyCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      let body: unknown = {};
      if (url.endsWith("/student/assessments")) {
        historyCalls += 1;
        body = { assessments: historyCalls === 1 ? [original] : [revisionRecord, original] };
      } else if (url.endsWith("/original-1/revise")) {
        body = {
          assessment_id: "revision-1",
          question: {
            id: "frac-004",
            concept_id: "adding-unlike-fractions",
            difficulty: "foundation",
            prompt: "Add 1/2 and 1/3.",
            options: ["2/5", "5/6"],
            visual: null,
          },
        };
      } else if (url.endsWith("/assessments/answer")) {
        body = {
          correct: true,
          explanation: "Both fractions now have denominator 6.",
          question: null,
          complete: true,
          repeated_mistake: {
            occurrence_id: "occurrence-2",
            entry_id: "bug-1",
            concept_id: "adding-unlike-fractions",
            category: "sign_error",
            occurrence_count: 2,
            priority: "high",
            previous_occurrence_at: "2025-01-01T00:00:00Z",
          },
        };
      } else if (url.endsWith("/results/revision-1")) {
        body = { correct: 1, total: 1 };
      }
      return { ok: true, json: async () => body } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <MemoryRouter>
        <TestScoresPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText(/0\/1 · 0%/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "View details" }));
    expect(await screen.findByText(/Your answer: 2\/5/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Revise incorrect questions" }));
    fireEvent.click(await screen.findByRole("button", { name: "5\/6" }));
    fireEvent.click(screen.getByRole("button", { name: /^5$/ }));
    fireEvent.click(screen.getByRole("button", { name: "Save revision answer" }));

    expect(await screen.findByRole("dialog", { name: "We noticed this mistake again!" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Remind Me Later" }));
    expect(await screen.findByText("Revision saved separately: 1/1 correct.")).toBeInTheDocument();
    await waitFor(() => expect(historyCalls).toBe(2));
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/student/assessments/original-1/revise",
      expect.objectContaining({ method: "POST" }),
    );
    expect(screen.getByText(/0\/1 · 0%/)).toBeInTheDocument();
  });
});
