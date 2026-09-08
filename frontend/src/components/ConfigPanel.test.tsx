import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { defaultConfig } from "../api/client";
import type { TranslationServicesState } from "../api/types";
import { globalConfigPatch } from "../ui/translationServices";
import { ConfigPanel } from "./ConfigPanel";

function serviceState(): TranslationServicesState {
  return {
    services: defaultConfig.llm_profiles,
    primary_service: defaultConfig.translation.primary_profile,
    fallback_chain: [],
  };
}

const serviceActions = {
  test: vi.fn(),
  save: vi.fn().mockResolvedValue(serviceState()),
  delete: vi.fn().mockResolvedValue(serviceState()),
  setChain: vi.fn().mockResolvedValue(serviceState()),
};

describe("ConfigPanel", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  it("exposes recognition-only mode and includes it in the saved settings", () => {
    const setConfig = vi.fn();
    render(<ConfigPanel config={defaultConfig} contentProfile="general"
      setContentProfile={vi.fn()} setConfig={setConfig} onSaveGlobal={vi.fn()} serviceActions={serviceActions} />);
    fireEvent.change(screen.getByLabelText("是否翻译"), { target: { value: "off" } });
    const updated = setConfig.mock.calls[0][0];
    expect(updated.translation.enabled).toBe(false);
    expect(globalConfigPatch(updated).translation.enabled).toBe(false);
  });

  it("renders JAV as a compact task content label and toggles it", () => {
    const setContentProfile = vi.fn();
    render(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="general"
        setContentProfile={setContentProfile}
        setConfig={vi.fn()}
        onSaveGlobal={vi.fn()}
        serviceActions={serviceActions}
      />,
    );

    const label = screen.getByRole("button", { name: "JAV 内容标签" });
    expect(label.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(label);
    expect(setContentProfile).toHaveBeenCalledWith("jav");
  });

  it("keeps regular settings save separate from translation services", async () => {
    const setConfig = vi.fn();
    const onSaveGlobal = vi.fn().mockResolvedValue(undefined);
    render(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={setConfig}
        onSaveGlobal={onSaveGlobal}
        serviceActions={serviceActions}
      />,
    );

    const save = screen.getByRole("button", { name: "保存常规设置" }) as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    fireEvent.change(screen.getByDisplayValue("models"), { target: { value: "custom-models" } });
    expect(setConfig).toHaveBeenCalled();
    expect(save.disabled).toBe(false);
    fireEvent.click(save);
    await vi.waitFor(() => expect(onSaveGlobal).toHaveBeenCalledWith(defaultConfig));

    const patch = globalConfigPatch(defaultConfig) as unknown as Record<string, unknown>;
    expect(patch).not.toHaveProperty("llm_profiles");
    expect(patch).not.toHaveProperty("llm");
    expect(patch.translation).not.toHaveProperty("primary_profile");
    expect(patch.translation).not.toHaveProperty("fallback_chain");
  });

  it("keeps regular settings dirty when saving fails without leaking a rejected promise", async () => {
    const onSaveGlobal = vi.fn().mockRejectedValue(new Error("save failed"));
    render(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={vi.fn()}
        onSaveGlobal={onSaveGlobal}
        serviceActions={serviceActions}
      />,
    );

    fireEvent.change(screen.getByDisplayValue("models"), { target: { value: "retry-models" } });
    const save = screen.getByRole("button", { name: "保存常规设置" }) as HTMLButtonElement;
    fireEvent.click(save);

    await vi.waitFor(() => expect(onSaveGlobal).toHaveBeenCalledTimes(1));
    await vi.waitFor(() => expect(save.disabled).toBe(false));
  });
});
