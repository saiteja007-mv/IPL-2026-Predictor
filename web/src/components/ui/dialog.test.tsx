import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Button } from "./button"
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

  it("skips a disabled base-ui Button at the end (Cancel -> Delete busy)", () => {
    const dialog = open(
      <>
        <Button>Cancel</Button>
        <Button disabled>Delete</Button>
      </>,
    );
    const cancel = screen.getByRole("button", { name: "Cancel" });
    cancel.focus();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(cancel).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(cancel).toHaveFocus();
  });

  it("skips a disabled Button at the start", () => {
    const dialog = open(
      <>
        <Button disabled>First</Button>
        <Button>Real</Button>
      </>,
    );
    const real = screen.getByRole("button", { name: "Real" });
    real.focus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(real).toHaveFocus();
  });

  it("works when the only enabled control sits between disabled and hidden ones", () => {
    const dialog = open(
      <>
        <Button disabled>A</Button>
        <input type="hidden" />
        <button tabIndex={-1}>Skipped</button>
        <Button>Mid</Button>
        <fieldset disabled>
          <input aria-label="in fieldset" />
        </fieldset>
        <button hidden>Hidden</button>
        <Button disabled>Z</Button>
      </>,
    );
    const mid = screen.getByRole("button", { name: "Mid" });
    mid.focus();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(mid).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Tab", shiftKey: true });
    expect(mid).toHaveFocus();
  });
});
