import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { TaskList } from "./TaskList";

describe("TaskList workflow badge", () => {
  afterEach(cleanup);
  it("shows legacy tasks without mode tiers and filters results", () => {
    render(
      <TaskList
        tasks={[
          { id: "basic-task", name: "基础任务", status: "queued", workflow_mode: "basic" },
          { id: "advanced-task", name: "进阶任务", status: "queued", workflow_mode: "advanced" },
        ]}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    expect(screen.queryByText("进阶两阶段")).toBeNull();
    expect(screen.getAllByRole("progressbar")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "已完成" }));
    expect(screen.getByText("没有匹配的任务")).toBeTruthy();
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
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    expect(screen.getByText("进阶模式 ASR 轨 2/3 失败")).toBeTruthy();
    expect(screen.queryByText("正在计算音频内容指纹")).toBeNull();
  });
});
