import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Button } from "./button";
import { Dialog, DialogContent, DialogTitle } from "./dialog";

function open(children?: React.ReactNode) {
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

const btn = (name: string) => screen.getByRole("button", { name });

// fireEvent returns false when the handler called preventDefault, i.e. the
// trap acted. jsdom never moves focus itself, so focus changes are the trap's.
const tab = (el: Element, shiftKey = false) =>
  fireEvent.keyDown(el, { key: "Tab", shiftKey });

describe("DialogContent focus trap", () => {
  it("wraps Tab from the last control to the first, and Shift+Tab back", () => {
    const dialog = open(
      <>
        <button>One</button>
        <button>Two</button>
      </>,
    );
    btn("Two").focus();
    expect(tab(dialog)).toBe(false);
    expect(btn("One")).toHaveFocus();
    expect(tab(dialog, true)).toBe(false);
    expect(btn("Two")).toHaveFocus();
  });

  it("leaves Tab alone in the middle (the browser moves focus)", () => {
    const dialog = open(
      <>
        <button>One</button>
        <button>Two</button>
        <button>Three</button>
      </>,
    );
    btn("Two").focus();
    expect(tab(dialog)).toBe(true);
    expect(tab(dialog, true)).toBe(true);
  });

  it("disabled Button last: Tab from the real last control wraps to the first", () => {
    const dialog = open(
      <>
        <Button>A</Button>
        <Button>B</Button>
        <Button disabled>Busy</Button>
      </>,
    );
    btn("B").focus();
    expect(tab(dialog)).toBe(false);
    expect(btn("A")).toHaveFocus();
  });

  it("disabled Button first: Shift+Tab from the real first control wraps to the last", () => {
    const dialog = open(
      <>
        <Button disabled>Busy</Button>
        <Button>A</Button>
        <Button>B</Button>
      </>,
    );
    btn("A").focus();
    expect(tab(dialog, true)).toBe(false);
    expect(btn("B")).toHaveFocus();
  });

  it("one enabled control among disabled, hidden and tabindex=-1 ones: both directions are held on it", () => {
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
    btn("Mid").focus();
    expect(tab(dialog)).toBe(false);
    expect(btn("Mid")).toHaveFocus();
    expect(tab(dialog, true)).toBe(false);
    expect(btn("Mid")).toHaveFocus();
  });

  it("with nothing tabbable it does not throw and keeps focus in the dialog", () => {
    const dialog = open(<Button disabled>Only</Button>);
    expect(() => tab(dialog)).not.toThrow();
    expect(tab(dialog, true)).toBe(false);
    expect(dialog.contains(document.activeElement)).toBe(true);
  });
});
