import {
  ArrowDownToLine,
  CheckCircle2,
  Clock3,
  FileText,
  Loader2,
  Pause,
  Play,
  Search,
  Square,
  Trash2,
} from "lucide-react";
import { useState } from "react";
import { AgentProgress } from './AgentProgress';
import type { TaskRecord } from "../api/types";
import { clampProgress, stageLabel, statusLabel } from "../ui/taskHelpers";
import { useConfirmation } from './ConfirmationProvider';

export function TaskList({
  tasks,
  onPause,
  onResume,
  onCancel,
  onDelete,
  onDownload,
  onOpen,
  backendUrl,
  createdTaskId,
  onDirtyChange,
}: {
  tasks: TaskRecord[];
  createdTaskId?: string;
  onDirtyChange?: (id: string, dirty: boolean) => void;
  backendUrl?: string;
  onPause: (id: string) => Promise<void>;
  onResume: (id: string) => Promise<void>;
  onCancel: (id: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onDownload: (id: string, kind: "original" | "translated" | "streaming") => Promise<void>;
  onOpen?: (task: TaskRecord) => void;
}) {
  const confirm = useConfirmation();
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [errorTaskId, setErrorTaskId] = useState("");
  const [pending, setPending] = useState("");
  async function act(id: string, action: () => Promise<void>) {
    setPending(id);
    setError("");
    try {
      await action();
    } catch (e) {
      setError(String(e));
      setErrorTaskId(id);
    } finally {
      setPending("");
    }
  }
  const shown = tasks.filter(
    (t) =>
      (filter === "all" ||
        (filter === "active"
          ? ["running", "paused", "queued"].includes(t.status)
          : t.status === filter)) &&
      (t.name || t.input_path || t.id)
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  return (
    <section className="task-board">
      {createdTaskId && tasks.some(task => task.id === createdTaskId) ? <p className="notice success" role="status">任务已创建，显示在列表首项。</p> : null}
      <div className="task-tools">
        <div className="tabs" aria-label="任务筛选">
          {[
            ["all", "全部任务"],
            ["active", "处理中"],
            ["completed", "已完成"],
            ["needs_attention", "待处理"],
            ["failed", "失败"],
          ].map(([id, label]) => (
            <button
              key={id}
              aria-pressed={filter === id}
              className={filter === id ? "selected" : ""}
              onClick={() => setFilter(id)}
            >
              {label}
              {id === "all" ? <span>{tasks.length}</span> : null}
            </button>
          ))}
        </div>
        <label className="search-field">
          <Search size={17} />
          <input
            aria-label="搜索任务"
            placeholder="搜索文件名"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      </div>
      {shown.length === 0 ? (
        <div className="empty-card">
          <span className="empty-glyph">
            <FileText size={30} />
          </span>
          <h2>
            {tasks.length ? "没有匹配的任务" : "你的下一份字幕，从这里开始。"}
          </h2>
          <p>
            {tasks.length
              ? "试试其他状态或文件名。"
              : "在工作台导入视频、音频或字幕，处理进度和结果将出现在这里。"}
          </p>
        </div>
      ) : (
        <div className="task-rows">
          {shown.map((task) => {
            const done = task.status === "completed";
            const active = ["running", "queued", "paused"].includes(
              task.status,
            );
            const progress = clampProgress(
              task.overall_progress ?? task.progress,
            );
            return (
              <article className={`result-card ${task.status}`} key={task.id} data-task-id={task.id}>
                <div className="result-header">
                  <span className={`result-icon ${done ? "success" : ""}`}>
                    {done ? <CheckCircle2 size={22} /> : <FileText size={22} />}
                  </span>
                  <div>
                    <h2>{task.name || task.input_path || task.id}</h2>
                    <p title={task.input_path}>
                      {task.input_path || "单音轨字幕处理"}
                    </p>
                  </div>
                  <span className={`status ${task.status}`}>
                    {statusLabel(task.status)}
                  </span>
                </div>
                <div className="result-body">
                  <div className="result-step">
                    <span>
                      {task.error ||
                        task.agent?.message ||
                        task.stage_detail ||
                        task.message ||
                        stageLabel(task.stage)}
                    </span>
                    {active ? (
                      <b>{progress}%</b>
                    ) : (
                      <small>
                        {task.input_type === 'batch' ? `${task.total_segments || 0} 个文件` : task.total_segments
                          ? `${task.total_segments} ${task.input_type === 'batch' ? '个文件' : task.agent?.schema === 'direct-translation-v1' ? '个对白单元' : '条字幕'}`
                          : "单音轨翻译"}
                      </small>
                    )}
                  </div>
                  {active ? (
                    <div
                      className="progress-line"
                      role="progressbar"
                      aria-valuenow={progress}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label="任务总进度"
                    >
                      <div style={{ width: `${progress}%` }} />
                    </div>
                  ) : null}
                  {task.warnings?.length ? (
                    <p className="notice warning">{task.warnings.join("；")}</p>
                  ) : null}
                  <AgentProgress task={task} backendUrl={backendUrl} onDirtyChange={onDirtyChange} />
                </div>
                <div className="result-footer">
                  <span>
                    <Clock3 size={14} />
                    {done
                      ? "处理完成 · 原文已保留"
                      : active
                        ? "任务设置已冻结"
                        : "原始文件未更改"}
                  </span>
                  <div className="row-actions">
                    {onOpen ? (
                      <button className="button-secondary" onClick={() => onOpen(task)}>
                        打开工作区
                      </button>
                    ) : null}
                    {task.artifacts?.map((a) => (
                      <button
                        className={
                          a.kind === "translated"
                            ? "button-primary"
                            : "button-secondary"
                        }
                        disabled={Boolean(pending)}
                        key={a.kind}
                        onClick={() =>
                          void act(task.id, () => onDownload(task.id, a.kind))
                        }
                      >
                        <ArrowDownToLine size={16} />
                        {a.kind === "translated" ? "下载译文" : a.kind === "streaming" ? "流式草稿" : "原始字幕"}
                      </button>
                    ))}
                    {task.status === "running" ? (
                      <button
                        aria-label="暂停"
                        disabled={Boolean(pending)}
                        onClick={() =>
                          void act(task.id, () => onPause(task.id))
                        }
                      >
                        <Pause size={16} />
                        暂停
                      </button>
                    ) : null}
                    {["paused", "needs_attention", "failed", "cancelled"].includes(task.status) && (task.input_type !== 'batch' || task.status === 'paused') ? (
                      <button
                        disabled={Boolean(pending)}
                        onClick={() =>
                          void act(task.id, () => onResume(task.id))
                        }
                      >
                        <Play size={16} />
                        {task.status === 'paused' ? '继续' : '继续处理'}
                      </button>
                    ) : null}
                    {active ? (
                      <button
                        disabled={Boolean(pending)}
                        onClick={() =>
                          void act(task.id, () => onCancel(task.id))
                        }
                      >
                        <Square size={15} />
                        取消
                      </button>
                    ) : (
                      <button
                        className="icon-button"
                        aria-label={`移除任务 ${task.name || task.id}`}
                        title="移除任务记录"
                        disabled={Boolean(pending)}
                        onClick={async () => {
                          if (await confirm({title: '移除任务记录', message: task.input_type === 'batch' ? `移除“${task.name || task.id}”及其文件任务记录？字幕和原始文件会保留。` : `移除“${task.name || task.id}”的记录？字幕和原始文件会保留。`, confirmLabel: '移除记录', cancelLabel: '保留任务'})) void act(task.id, () => onDelete(task.id));
                        }}
                      >
                        {pending === task.id ? (
                          <Loader2 size={16} className="spin" />
                        ) : (
                          <Trash2 size={16} />
                        )}
                      </button>
                    )}
                  </div>
                </div>
                {error && errorTaskId === task.id ? <p className="notice error" role="alert">{error}</p> : null}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
