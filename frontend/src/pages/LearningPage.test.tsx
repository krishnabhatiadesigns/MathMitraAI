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
  it("supports guest question and working uploads with stateless tutor feedback", async () => {
    let scanHeaders: HeadersInit | undefined;
    let tutorHeaders: HeadersInit | undefined;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/ocr/scan")) scanHeaders = init?.headers;
      if (url.endsWith("/tutor/session")) tutorHeaders = init?.headers;
      let body: unknown = {};
      if (url.endsWith("/curriculum/concepts")) {
        body = { concepts: [{ id: "adding-unlike-fractions", name: "Adding fractions" }] };
      } else if (url.endsWith("/curriculum/graph")) {
        body = { nodes: [] };
      } else if (url.endsWith("/ocr/scan")) {
        body = {
          lines: [
            {
              line_id: "line-1",
              latex: "What is 4 times 6?",
              confidence: 0.9,
              bbox: { x: 0, y: 0, width: 10, height: 10 },
              confirmed: false,
            },
          ],
          notice: "Confirm the transcription.",
        };
      } else if (url.endsWith("/tutor/session")) {
        body = {
          answer: "What operation connects the two side lengths?",
          source: "reviewed_fallback",
          uncertainty_notice: "Guest demo response.",
          hint_level: "nudge",
          session_id: null,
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

    expect(
      await screen.findByText(/Demo uploads and tutor hints need no sign-in/),
    ).toBeInTheDocument();
    const questionFile = new File(["question"], "question.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Upload a question image or PDF (optional)"), {
      target: { files: [questionFile] },
    });
    expect(await screen.findByDisplayValue("What is 4 times 6?")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Your answer"), {
      target: { value: "24" },
    });
    fireEvent.click(screen.getByRole("button", { name: "4" }));
    const workingFile = new File(["working"], "working.png", { type: "image/png" });
    fireEvent.change(
      screen.getByLabelText("Upload a photo or PDF of your working (optional)"),
      { target: { files: [workingFile] } },
    );
    expect(await screen.findByText(/Working transcription added/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Get a Socratic hint" }));
    expect(
      await screen.findByText("What operation connects the two side lengths?"),
    ).toBeInTheDocument();

    expect(scanHeaders).toEqual({});
    expect(tutorHeaders).toEqual({ "Content-Type": "application/json" });
  });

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
    fireEvent.click(screen.getByRole("button", { name: "5" }));
    fireEvent.change(
      screen.getByLabelText("Show your mathematical working (optional)"),
      { target: { value: "1/2 + 1/3 = 2/5" } },
    );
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
    expect(
      screen.queryByLabelText(/Upload a photo or PDF of your working/),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "5" }));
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

  it("scans a question without a topic, then records confidence before answer and working", async () => {
    localStorage.setItem("mathmitra_token", "student-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      void init;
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
      } else if (url.endsWith("/ocr/scan")) {
        body = {
          lines: [
            {
              line_id: "line-1",
              latex: "A garden is 4 m by 6 m. What is its area?",
              confidence: 0.9,
              bbox: { x: 0, y: 0, width: 10, height: 10 },
              confirmed: false,
            },
          ],
        };
      } else if (url.endsWith("/tutor/session")) {
        body = {
          answer: "Which measurements should you multiply?",
          source: "reviewed_fallback",
          uncertainty_notice: "This is a hint, not a verified score.",
          hint_level: "nudge",
          session_id: "tutor-session-1",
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

    const file = new File(["question-image"], "question.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText(/Upload a question image or PDF/), {
      target: { files: [file] },
    });
    await screen.findByDisplayValue("A garden is 4 m by 6 m. What is its area?");
    fireEvent.change(screen.getByLabelText("Your answer"), {
      target: { value: "24 square metres" },
    });
    expect(
      screen.queryByLabelText(/Upload a photo or PDF of your working/),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "4" }));
    expect(
      screen.getByLabelText(/Upload a photo or PDF of your working/),
    ).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Your working (optional)"), {
      target: { value: "4 times 6" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Get a Socratic hint" }));

    expect(await screen.findByText("Which measurements should you multiply?")).toBeInTheDocument();
    const tutorCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith("/tutor/session"),
    );
    expect(tutorCall).toBeDefined();
    expect(JSON.parse(String(tutorCall?.[1]?.body))).toMatchObject({
      topic: "uploaded-question",
      message: "A garden is 4 m by 6 m. What is its area?",
      student_response: "24 square metres",
      student_work: "4 times 6",
      confidence_before: 4,
    });
  });
});
