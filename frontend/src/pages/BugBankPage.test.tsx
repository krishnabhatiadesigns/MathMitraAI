import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import BugBankPage from "./BugBankPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("BugBankPage", () => {
  it("loads a student's mistake history and starts matching targeted practice", async () => {
    localStorage.setItem("mathmitra_token", "student-token");
    const entry = {
      id: "bug-1",
      concept_id: "adding-unlike-fractions",
      concept_name: "Adding unlike fractions",
      error_tag: "added_numerators_and_denominators",
      first_seen: "2026-01-01T10:00:00Z",
      last_seen: "2026-01-02T10:00:00Z",
      next_review_at: "2026-01-03T10:00:00Z",
      count: 2,
      status: "persisting",
      priority: "high",
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const body = url.endsWith("/student/bug-bank")
        ? { entries: [entry] }
        : url.endsWith("/student/bug-bank/bug-1")
          ? {
              ...entry,
              occurrences: [
                {
                  source: "adaptive_assessment",
                  concept_id: entry.concept_id,
                  question_id: "frac-004",
                  question_prompt: "Find 1/4 + 1/2.",
                  response: "1/6",
                  expected_answer: "3/4",
                  explanation: "Use a common denominator.",
                  working_text: null,
                  reflection_category: null,
                  reflection_note: null,
                  attempt_id: "attempt-1",
                  assessment_id: "assessment-1",
                  error_category: entry.error_tag,
                  priority_at_time: "high",
                  created_at: entry.last_seen,
                },
              ],
            }
          : {
              assessment_id: "practice-1",
              question: {
                id: "frac-004",
                concept_id: entry.concept_id,
                difficulty: "foundation",
                prompt: "Find 1/4 + 1/2.",
                options: ["1/6", "3/4"],
                visual: null,
              },
            };
      return { ok: true, json: async () => body } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <MemoryRouter>
        <BugBankPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText("Adding unlike fractions")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "View details" }));
    expect(await screen.findByText("Find 1/4 + 1/2.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Practise This Mistake" }));
    expect(await screen.findByRole("region", { name: "Targeted mistake practice" })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/student/bug-bank/bug-1/practice",
      expect.objectContaining({ method: "POST" }),
    );
  });
});
