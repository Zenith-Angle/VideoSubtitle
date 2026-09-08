import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api, defaultConfig } from "../api/client";
import { TaskCreator } from "./TaskCreator";
import type { DraftTask } from "../ui/taskHelpers";

vi.mock("@tauri-apps/api/core", () => ({ isTauri: () => false }));
vi.mock("@tauri-apps/api/webview", () => ({ getCurrentWebview: () => ({ onDragDropEvent: () => Promise.resolve(() => undefined) }) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn() }));

describe("TaskCreator workflow controls", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("keeps a batch directory with a media-like suffix and unwraps copied Windows paths", () => {
    const setDraft = vi.fn();
    const draft: DraftTask = { inputPath: "", outputDir: "", mode: "batch" };
    render(<TaskCreator config={defaultConfig} draft={draft} setDraft={setDraft} onCreate={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("本机目录路径"), { target: { value: '"E:\\media\\archive.mp4"' } });
    expect(setDraft).toHaveBeenCalledWith({ ...draft, inputPath: "E:\\media\\archive.mp4", mode: "batch" });
  });

  it("shows a rejected task submission and allows retry", async () => {
    render(<TaskCreator config={defaultConfig}
      draft={{ inputPath: "sample.srt", outputDir: "", mode: "subtitle" }}
      setDraft={vi.fn()} onCreate={vi.fn().mockRejectedValue(new Error("服务暂时不可用"))} />);
    fireEvent.click(screen.getByRole("button", { name: "创建任务" }));
    await screen.findByRole("alert");
    expect(screen.getByRole("alert").textContent).toBe("服务暂时不可用");
    expect((screen.getByRole("button", { name: "创建任务" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("switches workflow and source language while preserving task input state", () => {
    const setDraft = vi.fn();
    const initialDraft: DraftTask = { inputPath: "episode.mp4", outputDir: "", mode: "video" };
    render(
      <TaskCreator
        config={defaultConfig}
        draft={initialDraft}
        setDraft={setDraft}
        onCreate={vi.fn()}
      />,
    );

    expect(screen.queryByRole("button", { name: "进阶" })).toBeNull();
    fireEvent.change(screen.getByLabelText("内容语境"), { target: { value: "jav" } });
    expect(setDraft).toHaveBeenCalledWith({ ...initialDraft, contentProfile: "jav" });

    fireEvent.change(screen.getByLabelText("任务识别语言"), { target: { value: "ja" } });
    expect(setDraft).toHaveBeenCalledWith({ ...initialDraft, sourceLanguage: "ja" });
  });

  it("renders the inherited automatic language and disables ASR for subtitle input", () => {
    const draft: DraftTask = { inputPath: "episode.srt", outputDir: "", mode: "subtitle" };
    render(
      <TaskCreator
        config={defaultConfig}
        draft={draft}
        setDraft={vi.fn()}
        onCreate={vi.fn()}
      />,
    );

    expect((screen.getByLabelText("任务识别语言") as HTMLSelectElement).value).toBe("auto");
    expect((screen.getByLabelText("任务 ASR Preset") as HTMLSelectElement).disabled).toBe(true);
    expect(screen.queryByRole("button", { name: "进阶" })).toBeNull();
  });

  it("uses the same single ASR selector for advanced mode", () => {
    const draft: DraftTask = {
      inputPath: "episode.mp4",
      outputDir: "",
      mode: "video",
      workflowMode: "advanced",
    };
    render(
      <TaskCreator
        config={defaultConfig}
        draft={draft}
        setDraft={vi.fn()}
        onCreate={vi.fn()}
      />,
    );

    expect(screen.getByLabelText("任务 ASR Preset")).toBeTruthy();
    expect(screen.getByText("识别模型")).toBeTruthy();
  });

  it("submits a backend-local path in the external UI without a browser upload", async () => {
    const onCreate = vi.fn().mockResolvedValue(undefined);
    const setDraft = vi.fn();
    const localPath = "E:\\media\\sora-543.mp4";
    const initialDraft: DraftTask = { inputPath: "", outputDir: "", mode: "video", contentProfile: "jav" };
    const { container, rerender } = render(
      <TaskCreator
        config={defaultConfig}
        draft={initialDraft}
        setDraft={setDraft}
        onCreate={onCreate}
      />,
    );

    expect(container.querySelector('input[type="file"]')).toBeNull();
    fireEvent.change(screen.getByLabelText("本机文件路径"), { target: { value: localPath } });
    expect(setDraft).toHaveBeenCalledWith({ ...initialDraft, inputPath: localPath, mode: "video" });

    rerender(
      <TaskCreator
        config={defaultConfig}
        draft={{ ...initialDraft, inputPath: localPath }}
        setDraft={setDraft}
        onCreate={onCreate}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "创建任务" }));

    await vi.waitFor(() => expect(onCreate).toHaveBeenCalledWith(expect.objectContaining({
      input_path: localPath,
      content_profile: "jav",
    })));
  });

  it("uses the backend-local browser in the external UI and only returns a path", async () => {
    const localPath = "E:\\media\\selected.mp4";
    const setDraft = vi.fn();
    vi.spyOn(api, "browseLocalPaths").mockResolvedValue({
      current_path: "E:\\media",
      parent_path: "E:\\",
      roots: ["E:\\"],
      entries: [{ name: "selected.mp4", path: localPath, is_dir: false, size: 5 }],
    });
    const initialDraft: DraftTask = { inputPath: "", outputDir: "", mode: "video" };
    const { rerender } = render(
      <TaskCreator
        config={defaultConfig}
        draft={initialDraft}
        setDraft={setDraft}
        onCreate={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "选择本机文件" }));

    await vi.waitFor(() => expect(api.browseLocalPaths).toHaveBeenCalledWith({ path: undefined }, defaultConfig.backend_url));
    const latestDraft = { ...initialDraft, contentProfile: "jav" as const };
    rerender(
      <TaskCreator
        config={defaultConfig}
        draft={latestDraft}
        setDraft={setDraft}
        onCreate={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "selected.mp4" }));
    expect(setDraft).toHaveBeenCalledWith({ ...latestDraft, inputPath: localPath, mode: "video" });
  });

  it("clears stale entries after a local path navigation error", async () => {
    vi.spyOn(api, "browseLocalPaths")
      .mockResolvedValueOnce({
        current_path: "E:\\media",
        parent_path: "E:\\",
        roots: ["E:\\"],
        entries: [{ name: "old.mp4", path: "E:\\media\\old.mp4", is_dir: false, size: 5 }],
      })
      .mockRejectedValueOnce(new Error("本机路径不存在"));
    render(
      <TaskCreator
        config={defaultConfig}
        draft={{ inputPath: "", outputDir: "", mode: "video" }}
        setDraft={vi.fn()}
        onCreate={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "选择本机文件" }));
    expect(await screen.findByRole("button", { name: "old.mp4" })).toBeTruthy();
    fireEvent.change(screen.getByRole("textbox", { name: "当前本机路径" }), { target: { value: "E:\\missing" } });
    fireEvent.click(screen.getByRole("button", { name: "转到本机路径" }));

    expect((await screen.findByRole("alert")).textContent).toContain("本机路径不存在");
    expect(screen.queryByRole("button", { name: "old.mp4" })).toBeNull();
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
