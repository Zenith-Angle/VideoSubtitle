import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { defaultConfig } from "./api/client";
import { App } from "./App";

const actions = {
  setConfig: vi.fn(),
  saveConfig: vi.fn(),
  createTask: vi.fn(),
  downloadArtifact: vi.fn(),
  pauseTask: vi.fn(),
  resumeTask: vi.fn(),
  cancelTask: vi.fn(),
  deleteTask: vi.fn(),
  clearLogs: vi.fn(),
  refresh: vi.fn(),
};
const testConfig = {
  ...defaultConfig,
  translation: {
    ...defaultConfig.translation,
    fallback_chain: ["local_ct2_nllb"],
  },
};

vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({ onDragDropEvent: () => Promise.resolve(() => undefined) }),
}));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn() }));
vi.mock("./hooks/useBackend", () => ({
  useBackend: () => ({
    config: testConfig,
    health: { status: "online" },
    tasks: [],
    logs: [],
    models: [],
    loading: false,
    error: "后端操作失败",
    wsConnected: true,
    sessionReady: true,
    actions,
  }),
}));

describe("App control states", () => {
  afterEach(cleanup);

  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
  });

  it("shows backend errors and keeps the active backend address read-only", () => {
    render(<App />);

    expect(screen.getByText("后端操作失败")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "处理偏好" }));
    fireEvent.click(screen.getByText("本地模型与运行环境"));
    expect(screen.getByDisplayValue("http://127.0.0.1:18923")).toHaveProperty("readOnly", true);
  });

  it("does not expose deprecated fallback selection controls", () => {
    render(<App />);

    expect(screen.queryByRole("button", { name: "上移" })).toBeNull();
    expect(screen.queryByRole("button", { name: "下移" })).toBeNull();
    expect(screen.queryByText("翻译回退链")).toBeNull();
  });
});
