import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { TaskList } from "./TaskList";

describe("TaskList workflow badge", () => {
  it("labels basic and advanced tasks", () => {
    render(
      <TaskList
        tasks={[
          { id: "basic-task", name: "基础任务", status: "queued", workflow_mode: "basic" },
          { id: "advanced-task", name: "进阶任务", status: "queued", workflow_mode: "advanced" },
        ]}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onRetry={vi.fn()}
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    expect(screen.getAllByText("基础").length).toBeGreaterThan(0);
    expect(screen.getAllByText("进阶两阶段").length).toBeGreaterThan(0);
  });

  it("shows the task error instead of stale stage detail", () => {
    render(
      <TaskList
        tasks={[{
          id: "failed-task",
          name: "失败任务",
          status: "failed",
          stage: "failed",
          stage_detail: "正在计算音频内容指纹",
          message: "正在计算音频内容指纹",
          error: "进阶模式 ASR 轨 2/3 失败",
        }]}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onRetry={vi.fn()}
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    expect(screen.getByText("进阶模式 ASR 轨 2/3 失败")).toBeTruthy();
    expect(screen.queryByText("正在计算音频内容指纹")).toBeNull();
  });

  it("retries a failed task from its resumable stage", async () => {
    const onRetry = vi.fn();
    render(
      <TaskList
        tasks={[{
          id: "failed-task",
          name: "失败任务",
          status: "failed",
          stage: "failed",
          failed_stage: "asr_reconciling",
          retry_stage: "asr_reconciling",
          can_retry: true,
          error: "远程服务暂时不可用",
        }]}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onRetry={onRetry}
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    const retryButton = screen.getAllByRole("button", { name: "重试失败阶段" }).find((button) => !button.hasAttribute("disabled"));
    retryButton?.click();
    expect(onRetry).toHaveBeenCalledWith("failed-task");
  });
});
