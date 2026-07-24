import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api, defaultConfig } from "../api/client";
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

  it("preserves an unedited configured key, replaces a draft key, and clears with null", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined);
    const config = {
      ...defaultConfig,
      llm_profiles: [{
        ...defaultConfig.llm_profiles[0],
        api_key_configured: true,
        credential_source: "config" as const,
      }],
    };
    render(
      <ConfigPanel
        config={config}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={vi.fn()}
        onSave={onSave}
      />,
    );

    fireEvent.click(screen.getByText("DeepSeek Flash", { selector: ".profile-card-summary strong" }));
    const keyInput = screen.getByPlaceholderText("已配置，留空则保留") as HTMLInputElement;
    expect(keyInput.value).toBe("");
    fireEvent.click(screen.getByRole("button", { name: "保存配置" }));
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(onSave.mock.calls[0][0].llm_profiles[0]).not.toHaveProperty("api_key");

    fireEvent.change(keyInput, { target: { value: "replacement-key" } });
    fireEvent.click(screen.getByRole("button", { name: "保存配置" }));
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(2));
    expect(onSave.mock.calls[1][0].llm_profiles[0].api_key).toBe("replacement-key");

    fireEvent.click(screen.getByRole("button", { name: "清除密钥" }));
    fireEvent.click(screen.getByRole("button", { name: "保存配置" }));
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(3));
    expect(onSave.mock.calls[2][0].llm_profiles[0].api_key).toBeNull();
  });

  it("keeps the selected fallback order and blocks connection tests while changes are unsaved", () => {
    const remote = {
      ...defaultConfig.llm_profiles[0],
      id: "remote",
      name: "Remote",
      model: "remote-model",
      base_url: "https://remote.example.test/v1",
      enabled: true,
    };
    const config = {
      ...defaultConfig,
      llm_profiles: [...defaultConfig.llm_profiles, remote],
      translation: { ...defaultConfig.translation, fallback_chain: ["remote"] },
    };
    render(
      <ConfigPanel
        config={config}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={vi.fn()}
        onSave={vi.fn()}
      />,
    );

    const testButtons = screen.getAllByRole("button", { name: "测试连接（可能计费）" }) as HTMLButtonElement[];
    expect(testButtons.every((button) => !button.disabled)).toBe(true);
    expect((screen.getByLabelText("备用 Profile 1") as HTMLSelectElement).value).toBe("remote");
    fireEvent.change(screen.getByDisplayValue("models"), { target: { value: "custom-models" } });
    expect(testButtons.every((button) => button.disabled)).toBe(true);
  });

  it("shows the result of a saved profile connection test", async () => {
    vi.spyOn(api, "testLlmProfile").mockResolvedValue({
      ok: true,
      validation: "passed",
      message: "连接成功",
      latency_ms: 42,
      request_sent: true,
      cost_risk: true,
    });
    render(
      <ConfigPanel
        config={defaultConfig}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={vi.fn()}
        onSave={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "测试连接（可能计费）" }));

    expect((await screen.findByRole("status")).textContent).toContain("连接成功 · 42 ms");
    expect(api.testLlmProfile).toHaveBeenCalledWith("deepseek_flash", defaultConfig.backend_url);
  });

  it("allows a profile outside the current chain to become a fallback", () => {
    const setConfig = vi.fn();
    const remote = {
      ...defaultConfig.llm_profiles[0],
      id: "remote",
      name: "Remote",
      model: "remote-model",
      base_url: "https://remote.example.test/v1",
      enabled: false,
    };
    const config = {
      ...defaultConfig,
      llm_profiles: [...defaultConfig.llm_profiles, remote],
      translation: { ...defaultConfig.translation, fallback_chain: [] },
    };
    render(
      <ConfigPanel
        config={config}
        contentProfile="general"
        setContentProfile={vi.fn()}
        setConfig={setConfig}
        onSave={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /添加备用/ }));

    expect(setConfig).toHaveBeenCalledWith(expect.objectContaining({
      translation: expect.objectContaining({ fallback_chain: ["remote"] }),
    }));
  });
});
