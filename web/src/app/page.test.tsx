import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import Home from "./page";

vi.mock("next/cache", () => ({ cacheLife: () => {} }));

describe("Home", () => {
  it("shows a Match heading", async () => {
    render(await Home());
    expect(
      screen.getByRole("heading", { level: 1, name: "Match" }),
    ).toBeInTheDocument();
  });
});
