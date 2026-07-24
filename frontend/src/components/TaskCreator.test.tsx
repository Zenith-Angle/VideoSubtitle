import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { defaultConfig } from "../api/client";
import { TaskCreator } from "./TaskCreator";
import type { DraftTask } from "../ui/taskHelpers";

vi.mock("@tauri-apps/api/core", () => ({ isTauri: () => false }));
vi.mock("@tauri-apps/api/webview", () => ({ getCurrentWebview: () => ({ onDragDropEvent: () => Promise.resolve(() => undefined) }) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn() }));

describe("TaskCreator workflow controls", () => {
  afterEach(cleanup);

  it("switches workflow and source language while preserving task input state", () => {
    const setDraft = vi.fn();
    const initialDraft: DraftTask = { inputPath: "episode.mp4", outputDir: "", mode: "video" };
    render(
      <TaskCreator
        config={defaultConfig}
        draft={initialDraft}
        setDraft={setDraft}
        onCreate={vi.fn()}
        onCreateUploads={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "进阶" }));
    expect(setDraft).toHaveBeenCalledWith({ ...initialDraft, workflowMode: "advanced" });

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
        onCreateUploads={vi.fn()}
      />,
    );

    expect((screen.getByLabelText("任务识别语言") as HTMLSelectElement).value).toBe("auto");
    expect((screen.getByLabelText("任务 ASR Preset") as HTMLSelectElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "进阶" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("labels the selected preset as the advanced three-track configuration", () => {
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
        onCreateUploads={vi.fn()}
      />,
    );

    expect(screen.getByLabelText("任务三轨识别主配置")).toBeTruthy();
    expect(screen.getByText("三轨识别主配置")).toBeTruthy();
  });
});
