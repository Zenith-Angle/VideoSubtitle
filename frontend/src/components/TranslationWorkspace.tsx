import {
  Activity,
  CheckCircle2,
  CircleAlert,
  FileAudio,
  FileText,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Timer,
} from "lucide-react";
import type { AppConfig, TaskRecord, SubtitleTaskRequest } from "../api/types";
import type { DraftTask } from "../ui/taskHelpers";
import { stageLabel, statusLabel } from "../ui/taskHelpers";
import { AgentProgress } from "./AgentProgress";
import { TaskCreator } from "./TaskCreator";

type Actions = {
  createTask: (payload: SubtitleTaskRequest) => Promise<void>;
  pauseTask: (id: string) => Promise<void>;
  resumeTask: (id: string) => Promise<void>;
};

export function TranslationWorkspace({
  config,
  draft,
  setDraft,
  task,
  backendUrl,
  actions,
}: {
  config: AppConfig;
  draft: DraftTask;
  setDraft: (draft: DraftTask) => void;
  task?: TaskRecord;
  backendUrl?: string;
  actions: Actions;
}) {
  if (!task) {
    return (
      <div className="workspace-intro">
        <div className="workspace-hero">
          <div>
            <h2>把声音整理成可读、可复查的字幕。</h2>
            <p>拖入素材后，Agent 会保留原文证据、上下文和每一次审校结果。</p>
          </div>
          <div className="workspace-hero-mark"><Sparkles size={28} /></div>
        </div>
        <TaskCreator config={config} draft={draft} setDraft={setDraft} onCreate={actions.createTask} />
      </div>
    );
  }

  const active = ["running", "queued", "paused"].includes(task.status);
  const progress = Math.max(0, Math.min(100, task.overall_progress ?? task.progress ?? 0));
  const sourceName = task.name || task.input_path?.split(/[\\/]/).pop() || task.id;
  const agent = task.agent;

  return (
    <section className="translation-workspace" aria-label="翻译工作区">
      <div className="workspace-filebar">
        <div className="workspace-file-title">
          <span className="file-mark"><FileAudio size={18} /></span>
          <div><strong>{sourceName}</strong><small>{task.input_path || "本地字幕任务"}</small></div>
        </div>
        <div className="workspace-file-actions">
          <span className={`status ${task.status}`}>{statusLabel(task.status)}</span>
          {task.status === "running" ? <button onClick={() => void actions.pauseTask(task.id)}><Pause size={15} />暂停</button> : null}
          {["paused", "failed", "needs_attention"].includes(task.status) ? <button className="button-primary" onClick={() => void actions.resumeTask(task.id)}><Play size={15} />继续处理</button> : null}
        </div>
      </div>

      <div className="workspace-grid">
        <div className="workspace-editor-column">
          <div className="media-stage">
            <div className="media-stage-art"><FileText size={28} /><span>媒体预览</span><small>完成任务后可从字幕定位回放</small></div>
            <div className="timeline-track" aria-label="字幕处理时间轴"><span style={{ width: `${progress}%` }} /></div>
            <div className="timeline-meta"><span>{stageLabel(task.stage)}</span><b>{progress}%</b><span>{task.duration_seconds ? `${Math.round(task.duration_seconds / 60)} 分钟素材` : "正在读取媒体信息"}</span></div>
          </div>
          <div className="subtitle-canvas">
            <div className="canvas-heading"><div><span className="panel-label">字幕编辑</span><h3>原文与译文</h3></div><span className="canvas-hint">按问题筛选 · 保存后可继续处理</span></div>
            {agent ? <AgentProgress task={task} backendUrl={backendUrl} /> : <div className="editor-empty"><Activity size={20} /><p>Agent 正在建立字幕证据，完成第一批话语后会显示在这里。</p></div>}
          </div>
        </div>

        <aside className="agent-inspector">
          <div className="inspector-heading"><div><span className="panel-label">翻译 Agent</span><h3>{active ? "正在工作" : task.status === "completed" ? "已完成" : "需要关注"}</h3></div><span className={`agent-pulse ${active ? "active" : ""}`} /></div>
          <div className="agent-summary"><strong>{agent?.message || task.stage_detail || task.message || "正在准备任务"}</strong><div className="agent-progress-value"><span style={{ width: `${progress}%` }} /></div><div><span>{task.translated_count ?? agent?.ready ?? 0} / {task.total_segments ?? agent?.total ?? 0} 条已处理</span><b>{progress}%</b></div></div>
          <div className="inspector-metrics">
            <div><Timer size={16} /><span>当前阶段<small>{stageLabel(task.stage)}</small></span></div>
            <div><Gauge size={16} /><span>待核对<small>{agent?.warning_count ?? agent?.draft ?? 0} 条</small></span></div>
            <div><CircleAlert size={16} /><span>需要介入<small>{task.status === "needs_attention" ? "是" : "暂无"}</small></span></div>
          </div>
          <div className="agent-route"><span>处理路径</span><ol><li className="done"><CheckCircle2 size={14} />识别原文</li><li className={progress > 20 ? "done" : "current"}><CheckCircle2 size={14} />上下文翻译</li><li className={progress > 70 ? "done" : "current"}><CheckCircle2 size={14} />审校与自动打磨</li><li className={task.status === "completed" ? "done" : "current"}><CheckCircle2 size={14} />字幕导出</li></ol></div>
          <div className="inspector-footer"><button className="button-secondary"><RotateCcw size={15} />查看运行事件</button></div>
        </aside>
      </div>
    </section>
  );
}
