import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("MathMitra application shell", () => {
  it("renders an accessible skip link and theme control", () => {
    window.history.pushState({}, "", "/");
    render(<App />);
    expect(screen.getByRole("link", { name: "Skip to main content" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Switch to .* theme/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Switch language to Hindi" })).toHaveTextContent("हिंदी");
    expect(screen.getByRole("heading", { name: "Everything you need to make math click" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Adaptive practice/ })).toHaveAttribute("href", "#assessment");
    expect(screen.getByRole("link", { name: /AI math tutor/ })).toHaveAttribute("href", "#tutor");
    expect(screen.getByRole("link", { name: /Check your working/ })).toHaveAttribute("href", "#solution-check");
    expect(screen.getByRole("link", { name: /Progress & test scores/ })).toHaveAttribute("href", "/scores");
    expect(screen.getByRole("link", { name: /Your Bug Bank/ })).toHaveAttribute("href", "/bug-bank");
    expect(screen.getByRole("link", { name: /Teacher workspace/ })).toHaveAttribute("href", "/teacher");
  });

  it("switches the homepage language and remembers the selection", () => {
    window.history.pushState({}, "", "/");
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Switch language to Hindi" }));

    expect(screen.getByRole("heading", { name: "गणित सीखने के लिए सब कुछ एक जगह" })).toBeInTheDocument();
    expect(document.documentElement).toHaveAttribute("lang", "hi");
    expect(localStorage.getItem("mathmitra_language")).toBe("hi");
    expect(screen.getByRole("button", { name: "Switch language to English" })).toHaveTextContent("English");
  });

  it("resets demo progress and confirms saved records are retained", async () => {
    const demoStudent = {
      demonstration: true,
      name: "Demo Student",
      curriculum_profile_id: "in-ncert-cbse",
      educational_level: "middle",
      weak_concepts: [],
      recent_assessments: [],
    };
    const demoTeacher = {
      demonstration: true,
      student_count: 24,
      assessments_completed: 3,
      average_score: 67,
      common_weak_concepts: [],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const body = url.endsWith("/demo/student")
        ? demoStudent
        : url.endsWith("/demo/teacher")
          ? demoTeacher
          : url.endsWith("/curriculum/concepts")
            ? {
                concepts: [
                  {
                    id: "adding-unlike-fractions",
                    name: "Adding fractions with unlike denominators",
                    description: "Use a common denominator.",
                    educational_level: "middle",
                    difficulty: "application",
                    prerequisites: [],
                    related_concepts: [],
                  },
                ],
              }
            : url.endsWith("/curriculum/profiles")
                ? {
                    profiles: [
                      {
                        id: "in-ncert-cbse",
                        name: "India - NCERT/CBSE aligned",
                        region: "India",
                        status: "prototype",
                        version: "0.1.0",
                        content_review: "Prototype profile.",
                        levels: [
                          "primary",
                          "middle",
                          "secondary",
                          "senior_secondary",
                        ],
                      },
                    ],
                  }
              : {};
      return {
        ok: true,
        json: async () => body,
      } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    window.history.pushState({}, "", "/");
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "See demo" }));
    expect(screen.getByRole("button", { name: "Student" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    fireEvent.click(screen.getByRole("button", { name: "Teacher" }));
    expect(screen.getByRole("button", { name: "Teacher" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(await screen.findByRole("heading", { name: "Teacher demo" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Student" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/curriculum/concepts");
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/demo/student");
    });
    expect(screen.queryByLabelText("Solution photo, screenshot or PDF")).not.toBeInTheDocument();
    expect(
      screen.getByText("Start a diagnostic question to upload working linked to that question."),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText("Topic to analyze")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Rotation")).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Brightness/)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Trim edges/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    fireEvent.click(screen.getByRole("button", { name: "Register" }));
    const accountType = screen.getByLabelText("Account type");
    fireEvent.change(accountType, { target: { value: "teacher" } });
    expect(accountType).toHaveValue("teacher");
    const educationalStage = screen.getByLabelText("Educational stage");
    fireEvent.change(educationalStage, { target: { value: "secondary" } });
    expect(educationalStage).toHaveValue("secondary");

    fireEvent.click(await screen.findByRole("button", { name: "Reset demo progress" }));

    expect(
      await screen.findByText(/Sample data restored\. Saved assessment records were not deleted/),
    ).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith("/api/v1/demo/reset", { method: "POST" });
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/demo/student");
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/demo/teacher");
    });
  });

  it("shows question working upload after confidence and uses the answered question topic", async () => {
    let scanHeaders: HeadersInit | undefined;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/ocr/scan")) scanHeaders = init?.headers;
      const body = url.endsWith("/curriculum/concepts")
        ? {
            concepts: [
              {
                id: "adding-unlike-fractions",
                name: "Adding fractions",
                description: "Use a common denominator.",
                educational_level: "middle",
                difficulty: "application",
                prerequisites: [],
                related_concepts: [],
              },
              {
                id: "equivalent-fractions",
                name: "Equivalent fractions",
                description: "Equal fractions represent the same value.",
                educational_level: "middle",
                difficulty: "foundation",
                prerequisites: [],
                related_concepts: [],
              },
            ],
          }
        : url.endsWith("/curriculum/profiles")
          ? {
              profiles: [
                {
                  id: "in-ncert-cbse",
                  name: "India - NCERT/CBSE aligned",
                  region: "India",
                  status: "prototype",
                  version: "0.1.0",
                  content_review: "Prototype profile.",
                  levels: ["middle"],
                },
              ],
            }
          : url.endsWith("/health")
            ? { status: "ok", service: "mathmitra-api" }
            : url.endsWith("/demo/student")
              ? {
                  demonstration: true,
                  name: "Demo Student",
                  curriculum_profile_id: "in-ncert-cbse",
                  educational_level: "middle",
                  weak_concepts: [],
                  recent_assessments: [],
                }
              : url.endsWith("/demo/teacher")
                ? {
                    demonstration: true,
                    student_count: 0,
                    assessments_completed: 0,
                    average_score: 0,
                    common_weak_concepts: [],
                  }
                : url.endsWith("/assessments/start")
                  ? {
                      assessment_id: "assessment-1",
                      owner_token: "owner-token",
                      question: {
                        id: "equivalent-1",
                        concept_id: "equivalent-fractions",
                        difficulty: "foundation",
                        prompt: "Which fraction is equivalent to 1/2?",
                        options: ["2/4", "2/3"],
                        visual: null,
                      },
                    }
                  : url.endsWith("/ocr/scan")
                    ? {
                        lines: [
                          {
                            line_id: "line-1",
                            latex: "1/2 = 2/4",
                            confidence: 0.9,
                            bbox: { x: 0, y: 0, width: 10, height: 10 },
                            confirmed: false,
                          },
                        ],
                        notice: "Confirm the transcription.",
                      }
                  : {};
      return { ok: true, json: async () => body } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    window.history.pushState({}, "", "/");
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "See demo" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start diagnostic" }));
    fireEvent.click(
      await screen.findByRole("button", { name: "2/4" }),
    );
    expect(
      screen.queryByLabelText("Solution photo, screenshot or PDF"),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "4" }));

    expect(
      await screen.findByLabelText("Solution photo, screenshot or PDF"),
    ).toBeInTheDocument();
    expect(screen.getByText("Question topic:").parentElement).toHaveTextContent(
      "Equivalent fractions",
    );
    expect(screen.queryByLabelText("Topic to analyze")).not.toBeInTheDocument();
    const file = new File(["image-bytes"], "working.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Solution photo, screenshot or PDF"), {
      target: { files: [file] },
    });
    fireEvent.click(screen.getByRole("button", { name: "Scan solution" }));
    expect(await screen.findByDisplayValue("1/2 = 2/4")).toBeInTheDocument();
    expect(scanHeaders).toEqual({});
  });
});
