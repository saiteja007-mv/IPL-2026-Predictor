import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import * as api from "@/lib/api";
import PointsTablePage from "./page";

describe("Points table page", () => {
  it("names the season and marks only the top four with Q", async () => {
    const rows = ["A", "B", "C", "D", "E"].map((Team, i) => ({
      Team, M: 5, W: 5 - i, L: i, NR: 0, Pts: 10 - 2 * i, NRR: 0.5 - i / 10,
    }));
    vi.spyOn(api, "apiGet").mockResolvedValue({ season: 2026, rows });
    render(<PointsTablePage />);
    expect(await screen.findByRole("table", { name: "IPL 2026 points table" })).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: "Qualified" })).toHaveLength(4);
  });
});
