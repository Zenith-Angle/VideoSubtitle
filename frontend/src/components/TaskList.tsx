import { Activity, AlertTriangle, Download, Pause, Play, Square, Trash2 } from "lucide-react";
import type { TaskRecord, TaskStatus } from "../api/types";
import { clampProgress, stageLabel, statusLabel, taskProgressCaption, taskStageDetail, workflowModeLabel } from "../ui/taskHelpers";

export function TaskList({
  tasks,
  onPause,
  onResume,
  onCancel,
  onDelete,
  onDownload,
}: {
  tasks: TaskRecord[];
  onPause: (taskId: string) => Promise<void>;
  onResume: (taskId: string) => Promise<void>;
  onCancel: (taskId: string) => Promise<void>;
  onDelete: (taskId: string) => Promise<void>;
  onDownload: (taskId: string, kind: "original" | "translated") => Promise<void>;
}) {
  return (
    <section className="panel task-list">
      <div className="section-heading"><Activity size={18} /><h2>任务进度</h2></div>
      <div className="task-stack">
        {tasks.length === 0 ? <div className="empty-state">暂无任务</div> : tasks.map((task) => {
          const overallProgress = clampProgress(task.overall_progress ?? task.progress);
          const stageProgress = clampProgress(task.stage_progress ?? task.progress);
          const status = task.status as TaskStatus;
          const detail = task.error || task.stage_detail || task.message || stageLabel(task.stage);
          return (
            <article className="task-row" key={task.id}>
              <div className="task-row-header">
                <div><strong>{task.name || task.input_path || task.id}</strong><span>{detail}</span></div>
                <span className={`workflow-badge ${task.workflow_mode === "advanced" ? "advanced" : "basic"}`}>{workflowModeLabel(task.workflow_mode)}</span>
                <span className={`status ${status}`}>{statusLabel(task.status)}</span>
              </div>
              <div className="progress-meta"><span>{stageLabel(task.stage)}</span><strong>{taskStageDetail(task, stageProgress, overallProgress)}</strong></div>
              <div className="progress-line"><div style={{ width: `${stageProgress}%` }} /></div>
              <div className="overall-progress-line"><div style={{ width: `${overallProgress}%` }} /></div>
              <div className="progress-caption">{taskProgressCaption(task, overallProgress)}</div>
              {task.warnings?.length ? (
                <div className="task-warning" title={task.warnings.join("\n")}>
                  <AlertTriangle size={14} />
                  <span>{task.warnings[0]}{task.warnings.length > 1 ? `（另有 ${task.warnings.length - 1} 项）` : ""}</span>
                </div>
              ) : null}
              {task.artifacts?.length ? (
                <div className="artifact-actions" aria-label="字幕文件">
                  {task.artifacts.map((artifact) => (
                    <button key={artifact.kind} type="button" onClick={() => onDownload(task.id, artifact.kind)} title={artifact.basename}>
                      <Download size={15} />
                      {artifact.kind === "original" ? "原始字幕" : "翻译字幕"}
                    </button>
                  ))}
                </div>
              ) : null}
              <div className="task-actions">
                <button type="button" onClick={() => onPause(task.id)} disabled={status !== "running"}><Pause size={16} />暂停</button>
                <button type="button" onClick={() => onResume(task.id)} disabled={status !== "paused"}><Play size={16} />恢复</button>
                <button type="button" onClick={() => onCancel(task.id)} disabled={["completed", "failed", "cancelled"].includes(status)}><Square size={16} />取消</button>
                <button type="button" className="delete-btn" onClick={() => onDelete(task.id)} disabled={["running", "paused"].includes(status)}><Trash2 size={16} />删除</button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
