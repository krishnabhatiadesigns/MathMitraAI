import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import CurriculumPage from "./CurriculumPage";
import { LanguageProvider } from "../LanguageContext";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("student curriculum selection", () => {
  it("saves the selected class and shows the unreviewed chapter state", async () => {
    localStorage.setItem("mathmitra_token", "student-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/curriculum/classes")) {
        return {
          ok: true,
          json: async () => ({
            classes: [6, 7, 8].map((grade) => ({
              grade,
              label: `Class ${grade}`,
              curriculum_profile_id: "in-ncert-cbse",
              chapter_data_status: "pending_academic_review",
            })),
          }),
        } as Response;
      }
      if (url.endsWith("/curriculum/concepts")) {
        return {
          ok: true,
          json: async () => ({
            concepts: [
              {
                id: "adding-unlike-fractions",
                name: "Adding unlike fractions",
                description: "Use a common denominator to add fractions.",
                educational_level: "middle",
                difficulty: "foundation",
              },
            ],
          }),
        } as Response;
      }
      if (url.endsWith("/auth/me")) {
        return {
          ok: true,
          json: async () => ({
            id: "student-1",
            name: "Student",
            email: "student@example.test",
            role: "student",
            curriculum_profile_id: "in-ncert-cbse",
            educational_level: "middle",
            selected_class: null,
          }),
        } as Response;
      }
      if (url.endsWith("/student/class")) {
        expect(init?.method).toBe("PUT");
        expect(JSON.parse(String(init?.body))).toEqual({ grade: 7 });
        return {
          ok: true,
          json: async () => ({
            id: "student-1",
            name: "Student",
            email: "student@example.test",
            role: "student",
            curriculum_profile_id: "in-ncert-cbse",
            educational_level: "middle",
            selected_class: 7,
          }),
        } as Response;
      }
      if (url.endsWith("/curriculum/classes/7/chapters")) {
        return {
          ok: true,
          json: async () => ({
            grade: 7,
            chapters: [],
            content_review: "pending_academic_review",
            notice: "No verified chapter map is available.",
          }),
        } as Response;
      }
      if (url.startsWith("/api/v1/videos/recommend?")) {
        return {
          ok: true,
          json: async () => ({
            recommendations: [
              {
                topic: "adding-unlike-fractions",
                educational_level: "middle",
                title: "Fractions lesson",
                source: "Math channel",
                embed_url: "https://www.youtube.com/embed/abcdefghijk",
                review_status: "unverified",
                compatibility_score: 80,
              },
            ],
            notice: "Video recommendations may be unverified.",
          }),
        } as Response;
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <LanguageProvider>
        <MemoryRouter>
          <CurriculumPage />
        </MemoryRouter>
      </LanguageProvider>,
    );

    const classSelect = await screen.findByLabelText("Class");
    fireEvent.change(classSelect, { target: { value: "7" } });

    expect(await screen.findByText("Your class selection is saved as Class 7."))
      .toBeInTheDocument();
    expect(await screen.findByText("No verified chapter map is available."))
      .toBeInTheDocument();
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/curriculum/classes/7/chapters",
      );
    });

    fireEvent.click(await screen.findByText("Adding unlike fractions"));
    fireEvent.click(screen.getByRole("button", { name: /Learn/ }));
    expect(await screen.findByText("Detailed learning videos")).toBeInTheDocument();
    expect(await screen.findByText("Fractions lesson")).toBeInTheDocument();
    await waitFor(() => {
      const videoSearch = fetchMock.mock.calls.find(([input]) =>
        String(input).startsWith("/api/v1/videos/recommend?"),
      );
      expect(videoSearch).toBeDefined();
      expect(String(videoSearch?.[0])).toContain("detailed");
    });

    fireEvent.click(screen.getByRole("button", { name: /Revise/ }));
    expect(await screen.findByText("One-shot revision videos")).toBeInTheDocument();
    await waitFor(() => {
      const videoSearches = fetchMock.mock.calls
        .map(([input]) => String(input))
        .filter((input) => input.startsWith("/api/v1/videos/recommend?"));
      expect(videoSearches).toHaveLength(2);
      expect(videoSearches[1]).toContain("one+shot");
    });
  });
});
