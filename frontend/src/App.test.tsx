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

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/curriculum/concepts");
      expect(fetchMock).toHaveBeenCalledWith("/api/v1/demo/student");
    });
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
});
