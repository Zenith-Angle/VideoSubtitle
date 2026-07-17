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
        onCancel={vi.fn()}
        onDelete={vi.fn()}
        onDownload={vi.fn()}
      />,
    );

    expect(screen.getAllByText("基础").length).toBeGreaterThan(0);
    expect(screen.getAllByText("进阶共识").length).toBeGreaterThan(0);
  });
});
