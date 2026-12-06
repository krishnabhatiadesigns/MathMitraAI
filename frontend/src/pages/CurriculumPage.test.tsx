import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import CurriculumPage from "./CurriculumPage";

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
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter>
        <CurriculumPage />
      </MemoryRouter>,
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
  });
});
