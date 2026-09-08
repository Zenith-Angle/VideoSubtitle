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

  it("keeps recognition-only changes local until saved", async () => {
    const setConfig = vi.fn();
    const save = vi.fn().mockResolvedValue(undefined);
    render(<ConfigPanel config={defaultConfig} contentProfile="general"
      setContentProfile={vi.fn()} setConfig={setConfig} onSaveGlobal={save} serviceActions={serviceActions} />);
    fireEvent.change(screen.getByLabelText("是否翻译"), { target: { value: "off" } });
    expect(setConfig).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "保存处理偏好" }));
    await vi.waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    const updated = save.mock.calls[0][0];
    expect(updated.translation.enabled).toBe(false);
    expect(globalConfigPatch(updated).translation.enabled).toBe(false);
  });

  it("saves a glossary and rejects malformed entries", async () => {
    const save = vi.fn().mockResolvedValue(undefined);
    render(<ConfigPanel config={defaultConfig} contentProfile="general" setContentProfile={vi.fn()} setConfig={vi.fn()} onSaveGlobal={save} serviceActions={serviceActions} />);
    fireEvent.change(screen.getByLabelText(/术语表/), { target: { value: "malformed" } });
    fireEvent.click(screen.getByRole("button", { name: "保存处理偏好" }));
    expect(save).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toContain("每行一项");
    fireEvent.change(screen.getByLabelText(/术语表/), { target: { value: "Atlas = 阿特拉斯" } });
    fireEvent.click(screen.getByRole("button", { name: "保存处理偏好" }));
    await vi.waitFor(() => expect(save).toHaveBeenCalledWith(expect.objectContaining({ translation: expect.objectContaining({ glossary: { Atlas: "阿特拉斯" } }) })));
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

    const save = screen.getByRole("button", { name: "保存处理偏好" }) as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    fireEvent.change(screen.getByDisplayValue("models"), { target: { value: "custom-models" } });
    expect(setConfig).not.toHaveBeenCalled();
    expect(save.disabled).toBe(false);
    fireEvent.click(save);
    await vi.waitFor(() => expect(onSaveGlobal).toHaveBeenCalledWith(expect.objectContaining({ paths: expect.objectContaining({ model_dir: "custom-models" }) })));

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
    const save = screen.getByRole("button", { name: "保存处理偏好" }) as HTMLButtonElement;
    fireEvent.click(save);

    await vi.waitFor(() => expect(onSaveGlobal).toHaveBeenCalledTimes(1));
    await vi.waitFor(() => expect(save.disabled).toBe(false));
  });
});
