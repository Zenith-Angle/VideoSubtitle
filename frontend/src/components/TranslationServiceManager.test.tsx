import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { defaultConfig } from "../api/client";
import type { LlmProfile, TranslationServicesState } from "../api/types";
import { TranslationServiceManager, type TranslationServiceActions } from "./TranslationServiceManager";

function state(services = defaultConfig.llm_profiles, primary = "deepseek_flash", fallback: string[] = []): TranslationServicesState {
  return { services, primary_service: primary, fallback_chain: fallback };
}

function actions(overrides: Partial<TranslationServiceActions> = {}): TranslationServiceActions {
  return {
    test: vi.fn().mockResolvedValue({
      ok: true,
      validation: "remote_completion",
      message: "连接成功",
      latency_ms: 42,
      request_sent: true,
      cost_risk: true,
    }),
    save: vi.fn().mockResolvedValue(state()),
    delete: vi.fn().mockResolvedValue(state()),
    setChain: vi.fn().mockResolvedValue(state()),
    ...overrides,
  };
}

describe("TranslationServiceManager", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  it("uses a focused create flow, hides advanced fields, and tests an unsaved service", async () => {
    const serviceActions = actions();
    render(<TranslationServiceManager config={defaultConfig} actions={serviceActions} />);

    fireEvent.click(screen.getByRole("button", { name: "新增服务" }));

    expect(screen.getByRole("dialog").getAttribute("aria-modal")).toBe("true");
    expect(screen.getByRole("tab", { name: "连接与鉴权" }).getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tab", { name: "请求与输出" }).getAttribute("aria-selected")).toBe("false");
    fireEvent.change(screen.getByLabelText("服务名称"), { target: { value: "OC Test" } });
    fireEvent.change(screen.getByLabelText("模型名称（展示）"), { target: { value: "DeepSeek V4 Flash" } });
    fireEvent.change(screen.getByLabelText("模型 ID（请求值）"), { target: { value: "deepseek-v4-flash" } });
    fireEvent.change(screen.getByLabelText("Base URL"), { target: { value: "https://api.example.test" } });
    fireEvent.change(screen.getByPlaceholderText("输入 API Key"), { target: { value: "test-placeholder-key" } });
    fireEvent.click(screen.getByRole("button", { name: "测试连接（可能计费）" }));

    await vi.waitFor(() => expect(serviceActions.test).toHaveBeenCalledTimes(1));
    expect(serviceActions.test).toHaveBeenCalledWith(expect.objectContaining({
      profile: expect.objectContaining({
        display_name: "OC Test",
        model_name: "DeepSeek V4 Flash",
        model_id: "deepseek-v4-flash",
      }),
      credential_action: "replace",
      api_key: "test-placeholder-key",
      acknowledge_cost: true,
    }));
    expect(await screen.findByText("连接成功 · 42 ms")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Base URL"), { target: { value: "https://changed.example.test" } });
    expect(screen.queryByText("连接成功 · 42 ms")).toBeNull();
  });

  it("saves and activates a new service without mixing profile fields into global config", async () => {
    const savedProfile: LlmProfile = {
      ...defaultConfig.llm_profiles[0],
      id: "service-new",
      name: "OC Test",
      model_name: "DeepSeek V4 Flash",
      api_key_configured: true,
    };
    const serviceActions = actions({ save: vi.fn().mockResolvedValue(state([...defaultConfig.llm_profiles, savedProfile], "service-new")) });
    render(<TranslationServiceManager config={defaultConfig} actions={serviceActions} />);
    fireEvent.click(screen.getByRole("button", { name: "新增服务" }));
    fireEvent.change(screen.getByLabelText("服务名称"), { target: { value: "OC Test" } });
    fireEvent.change(screen.getByLabelText("模型名称（展示）"), { target: { value: "DeepSeek V4 Flash" } });
    fireEvent.change(screen.getByLabelText("模型 ID（请求值）"), { target: { value: "deepseek-v4-flash" } });
    fireEvent.change(screen.getByLabelText("Base URL"), { target: { value: "https://api.example.test" } });
    fireEvent.change(screen.getByPlaceholderText("输入 API Key"), { target: { value: "test-placeholder-key" } });
    fireEvent.click(screen.getByRole("button", { name: "保存并设为主要" }));

    await vi.waitFor(() => expect(serviceActions.save).toHaveBeenCalledTimes(1));
    expect(serviceActions.save).toHaveBeenCalledWith(expect.stringMatching(/^service-/), expect.objectContaining({
      credential_action: "replace",
      api_key: "test-placeholder-key",
      make_primary: true,
    }));
  });

  it("creates a service from an environment variable without requiring an inline key", async () => {
    const serviceActions = actions();
    render(<TranslationServiceManager config={defaultConfig} actions={serviceActions} />);
    fireEvent.click(screen.getByRole("button", { name: "新增服务" }));
    fireEvent.change(screen.getByLabelText("服务名称"), { target: { value: "Environment Gateway" } });
    fireEvent.change(screen.getByLabelText("模型 ID（请求值）"), { target: { value: "environment-model" } });
    fireEvent.change(screen.getByLabelText("Base URL"), { target: { value: "https://environment.example.test/v1" } });
    fireEvent.click(screen.getByRole("tab", { name: "请求与输出" }));
    fireEvent.change(screen.getByLabelText("API Key 环境变量"), { target: { value: "VIDEOSUBTITLE_GATEWAY_KEY" } });
    fireEvent.click(screen.getByRole("button", { name: "保存服务" }));

    await vi.waitFor(() => expect(serviceActions.save).toHaveBeenCalledTimes(1));
    expect(serviceActions.save).toHaveBeenCalledWith(expect.stringMatching(/^service-/), expect.objectContaining({
      credential_action: "replace",
      profile: expect.objectContaining({ api_key_env: "VIDEOSUBTITLE_GATEWAY_KEY" }),
    }));
    expect(serviceActions.save).toHaveBeenCalledWith(expect.any(String), expect.not.objectContaining({ api_key: expect.anything() }));
  });

  it("keeps or explicitly clears an existing credential", async () => {
    const configured = {
      ...defaultConfig.llm_profiles[0],
      api_key_configured: true,
      credential_source: "config" as const,
    };
    const serviceActions = actions({ save: vi.fn().mockResolvedValue(state([configured])) });
    const { rerender } = render(
      <TranslationServiceManager config={{ ...defaultConfig, llm_profiles: [configured] }} actions={serviceActions} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "编辑 DeepSeek Flash" }));
    fireEvent.click(screen.getByRole("button", { name: "保存服务" }));
    await vi.waitFor(() => expect(serviceActions.save).toHaveBeenCalledTimes(1));
    expect(serviceActions.save).toHaveBeenLastCalledWith("deepseek_flash", expect.not.objectContaining({ api_key: expect.anything() }));
    expect(serviceActions.save).toHaveBeenLastCalledWith("deepseek_flash", expect.objectContaining({ credential_action: "keep" }));

    rerender(<TranslationServiceManager config={{ ...defaultConfig, llm_profiles: [configured] }} actions={serviceActions} />);
    fireEvent.click(screen.getByRole("button", { name: "编辑 DeepSeek Flash" }));
    fireEvent.click(screen.getByRole("button", { name: "清除 API Key" }));
    fireEvent.click(screen.getByRole("button", { name: "保存服务" }));
    await vi.waitFor(() => expect(serviceActions.save).toHaveBeenCalledTimes(2));
    expect(serviceActions.save).toHaveBeenLastCalledWith("deepseek_flash", expect.objectContaining({ credential_action: "clear" }));
  });

  it("shows explicit fallback selection and persists routing independently", async () => {
    const remote: LlmProfile = {
      ...defaultConfig.llm_profiles[0],
      id: "remote",
      name: "Remote",
      model: "remote-model",
      model_name: "Remote Model",
      base_url: "https://remote.example.test",
      enabled: false,
    };
    const serviceActions = actions();
    render(<TranslationServiceManager config={{ ...defaultConfig, llm_profiles: [...defaultConfig.llm_profiles, remote] }} actions={serviceActions} />);

    expect((screen.getByLabelText("选择备用服务") as HTMLSelectElement).value).toBe("remote");
    fireEvent.click(screen.getByRole("button", { name: "添加备用" }));

    await vi.waitFor(() => expect(serviceActions.setChain).toHaveBeenCalledWith(["deepseek_flash", "remote"]));
  });
});
