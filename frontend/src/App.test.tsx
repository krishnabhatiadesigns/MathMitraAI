import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "./App";

describe("MathMitra application shell", () => {
  it("renders an accessible skip link and theme control", () => {
    window.history.pushState({}, "", "/");
    render(<App />);
    expect(screen.getByRole("link", { name: "Skip to main content" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Switch to .* theme/i })).toBeInTheDocument();
  });
});
