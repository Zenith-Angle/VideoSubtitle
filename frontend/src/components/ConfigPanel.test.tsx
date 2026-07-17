import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { defaultConfig } from "../api/client";
import { ConfigPanel } from "./ConfigPanel";


describe("ConfigPanel content labels", () => {
  afterEach(cleanup);

  it("renders JAV as a compact task content label and toggles it", () => {
    const setContentProfile = vi.fn();
    const { rerender } = render(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="general"
        setContentProfile={setContentProfile}
        setConfig={vi.fn()}
        onSave={vi.fn()}
      />,
    );

    const label = screen.getByRole("button", { name: "JAV 内容标签" });
    expect(label.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(label);
    expect(setContentProfile).toHaveBeenCalledWith("jav");

    rerender(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="jav"
        setContentProfile={setContentProfile}
        setConfig={vi.fn()}
        onSave={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: "JAV 内容标签" }).getAttribute("aria-pressed")).toBe("true");
  });
});
