import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import LearningPage from "./LearningPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("LearningPage repeated-mistake alert", () => {
  it("shows a repeat alert only after the saved response and lets the student defer it", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const body = url.endsWith("/curriculum/concepts")
        ? {
            concepts: [
              { id: "adding-unlike-fractions", name: "Adding fractions" },
            ],
          }
        : url.endsWith("/curriculum/graph")
          ? { nodes: [] }
          : url.endsWith("/assessments/start")
            ? {
                assessment_id: "assessment-1",
                question: {
                  id: "fraction-1",
                  concept_id: "adding-unlike-fractions",
                  difficulty: "foundation",
                  prompt: "Add 1/2 and 1/3.",
                  options: ["2/5", "5/6"],
                  visual: null,
                },
              }
            : url.endsWith("/assessments/answer")
              ? {
                  correct: false,
                  explanation: "Use a common denominator.",
                  question: {
                    id: "fraction-2",
                    concept_id: "adding-unlike-fractions",
                    difficulty: "foundation",
                    prompt: "Add 1/4 and 1/2.",
                    options: ["2/6", "3/4"],
                    visual: null,
                  },
                  remaining: 1,
                  complete: false,
                  confidence_pattern: "confident_wrong",
                  repeated_mistake: {
                    occurrence_id: "occurrence-2",
                    entry_id: "bug-1",
                    concept_id: "adding-unlike-fractions",
                    category: "added_numerators_and_denominators",
                    occurrence_count: 2,
                    priority: "high",
                    previous_occurrence_at: "2025-01-01T00:00:00Z",
                  },
                }
              : {};
      return {
        ok: true,
        json: async () => body,
      } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <MemoryRouter>
        <LearningPage />
      </MemoryRouter>,
    );

    fireEvent.click(
      await screen.findByRole("button", {
        name: "Start adaptive practice / diagnostic",
      }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "2/5" }));
    fireEvent.change(
      screen.getByLabelText("Show your mathematical working (optional)"),
      { target: { value: "1/2 + 1/3 = 2/5" } },
    );
    fireEvent.click(screen.getByRole("button", { name: "5" }));
    fireEvent.click(screen.getByRole("button", { name: "Submit response" }));

    const alert = await screen.findByRole("dialog", {
      name: "We noticed this mistake again!",
    });
    expect(alert).toHaveTextContent("occurred 2 times");
    fireEvent.change(screen.getByLabelText("Choose the closest description"), {
      target: { value: "stuck_midway" },
    });
    fireEvent.click(screen.getByLabelText("I partially solved this question."));
    fireEvent.change(screen.getByLabelText("Optional explanation"), {
      target: { value: "I got stuck finding the common denominator." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save reflection" }));
    expect(await screen.findByText("Your reflection was saved.")).toBeInTheDocument();
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/assessments/answer",
        expect.objectContaining({
          method: "POST",
          body: expect.stringContaining("1/2 + 1/3 = 2/5"),
        }),
      );
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/assessments/reflection",
        expect.objectContaining({ method: "POST" }),
      );
    });

    fireEvent.click(screen.getByRole("button", { name: "Remind Me Later" }));
    expect(
      screen.queryByRole("dialog", { name: "We noticed this mistake again!" }),
    ).not.toBeInTheDocument();
  });

  it("requires OCR correction before attaching uploaded working to an answer", async () => {
    localStorage.setItem("mathmitra_token", "student-token");
    const upload = {
      id: "upload-1",
      assessment_id: "assessment-1",
      question_id: "fraction-1",
      filename: "working.png",
      content_type: "image/png",
      lines: [
        {
          line_id: "line-1",
          latex: "x+1",
          confidence: 0.7,
          bbox: { x: 1, y: 1, width: 10, height: 10 },
          confirmed: false,
        },
      ],
      confirmed: false,
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      let body: unknown = {};
      if (url.endsWith("/curriculum/concepts")) {
        body = { concepts: [{ id: "adding-unlike-fractions", name: "Adding fractions" }] };
      } else if (url.endsWith("/curriculum/graph")) {
        body = { nodes: [] };
      } else if (url.endsWith("/auth/me")) {
        body = { current_concept_id: null };
      } else if (url.endsWith("/student/revision-plan")) {
        body = { entries: [] };
      } else if (url.endsWith("/assessments/start")) {
        body = {
          assessment_id: "assessment-1",
          question: {
            id: "fraction-1",
            concept_id: "adding-unlike-fractions",
            difficulty: "foundation",
            prompt: "Add 1/2 and 1/3.",
            options: ["2/5", "5/6"],
            visual: null,
          },
        };
      } else if (url.endsWith("/working-uploads")) {
        body = upload;
      } else if (url.endsWith("/working-uploads/upload-1/confirm")) {
        const requestBody = JSON.parse(String(init?.body)) as {
          lines: typeof upload.lines;
        };
        body = {
          ...upload,
          confirmed: true,
          lines: requestBody.lines.map((line) => ({ ...line, confirmed: true })),
        };
      } else if (url.endsWith("/steps/verify")) {
        body = {
          lines: [
            {
              line_id: "line-1",
              latex: "x+2",
              status: "unverifiable",
              message: "There is no verifiable preceding step for comparison.",
              error_hypotheses: [],
            },
          ],
        };
      } else if (url.endsWith("/assessments/answer")) {
        body = {
          attempt_id: "attempt-1",
          correct: true,
          explanation: "Use a common denominator.",
          question: null,
          remaining: 0,
          complete: false,
          confidence_pattern: "confident_correct",
          repeated_mistake: null,
        };
      }
      return { ok: true, json: async () => body } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <MemoryRouter>
        <LearningPage />
      </MemoryRouter>,
    );

    fireEvent.click(
      await screen.findByRole("button", {
        name: "Start adaptive practice / diagnostic",
      }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "2/5" }));
    fireEvent.click(screen.getByLabelText(/Store my upload temporarily for OCR/));
    const file = new File(["image-bytes"], "working.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText(/Upload a photo or PDF/), {
      target: { files: [file] },
    });
    const ocrLine = await screen.findByDisplayValue("x+1");
    expect(
      screen.getByRole("button", { name: "Submit response" }),
    ).toBeDisabled();
    fireEvent.change(ocrLine, { target: { value: "x+2" } });
    fireEvent.click(
      screen.getByRole("button", { name: "Confirm corrected transcription" }),
    );
    await screen.findByText("Corrected transcription saved and checked symbolically.");
    expect(await screen.findByText("line-1: unverifiable")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "5" }));
    fireEvent.click(screen.getByRole("button", { name: "Submit response" }));

    await screen.findByText(/confident correct\. Correct\./i);
    const answerCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith("/assessments/answer"),
    );
    expect(answerCall).toBeDefined();
    const submitted = JSON.parse(String(answerCall?.[1]?.body)) as {
      working_upload_ids: string[];
    };
    expect(submitted.working_upload_ids).toEqual(["upload-1"]);
  });
});
