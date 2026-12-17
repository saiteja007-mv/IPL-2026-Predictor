import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Dialog, DialogContent, DialogTitle } from "./dialog";

function open(children: React.ReactNode) {
  render(
    <Dialog open>
      <DialogContent showCloseButton={false}>
        <DialogTitle>T</DialogTitle>
        {children}
      </DialogContent>
    </Dialog>,
  );
  return screen.getByRole("dialog");
}

describe("DialogContent focus trap", () => {
  it("wraps Tab and Shift+Tab at the ends", () => {
    const dialog = open(
      <>
        <button>One</button>
        <button>Two</button>
      </>,
    );
    const one = screen.getByRole("button", { name: "One" });
    const two = screen.getByRole("button", { name: "Two" });
    two.focus();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(one).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(two).toHaveFocus();
  });

  it("keeps focus on the only control", () => {
    const dialog = open(<button>Only</button>);
    const only = screen.getByRole("button", { name: "Only" });
    only.focus();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(only).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(only).toHaveFocus();
  });
});
