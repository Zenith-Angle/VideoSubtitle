import {
  ArrowUpRight,
  AudioLines,
  ChevronRight,
  CircleHelp,
  FolderClock,
  Gauge,
  Globe2,
  LayoutGrid,
  Moon,
  RefreshCw,
  Settings2,
  Sun,
  Workflow,
} from "lucide-react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import { useBackend } from "./hooks/useBackend";
import { ConfigPanel } from "./components/ConfigPanel";
import { LogPanel } from "./components/LogPanel";
import { ModelPanel } from "./components/ModelPanel";
import { TaskList } from "./components/TaskList";
import { TranslationServiceManager } from "./components/TranslationServiceManager";
import { TranslationWorkspace } from "./components/TranslationWorkspace";
import { WindowTitleBar } from "./components/WindowTitleBar";
import type { DraftTask } from "./ui/taskHelpers";

type Page = "workspace" | "tasks" | "services" | "settings";
const sections = [
  {
    id: "workspace" as Page,
    label: "工作台",
    icon: LayoutGrid,
    title: "让每一句，都准确传达。",
    description: "本地识别、上下文翻译与自动审校，生成可直接使用的中文字幕。",
  },
  {
    id: "tasks" as Page,
    label: "任务与结果",
    icon: FolderClock,
    title: "每一步处理，都有迹可循。",
    description: "查看当前任务，下载原文与译文，继续处理你的素材。",
  },
  {
    id: "services" as Page,
    label: "翻译服务",
    icon: Workflow,
    title: "连接你信任的翻译模型。",
    description:
      "统一管理连接、模型与请求预算。服务失败时，按你设定的顺序切换。",
  },
  {
    id: "settings" as Page,
    label: "处理偏好",
    icon: Settings2,
    title: "把你的翻译标准，设为默认。",
    description:
      "调整语言、语境和术语。保存后对新任务生效，正在处理的任务不受影响。",
  },
];

export function App() {
  const {
    config,
    health,
    tasks,
    logs,
    models,
    loading,
    error,
    wsConnected,
    actions,
  } = useBackend();
  const [page, setActivePage] = useState<Page>("workspace");
  const [selectedTaskId, setSelectedTaskId] = useState<string>();
  const [settingsDirty, setSettingsDirty] = useState(false);
  function setPage(next: Page) {
    if (next === page) return;
    if (
      page === "settings" &&
      settingsDirty &&
      !window.confirm("处理偏好尚未保存。离开此页会放弃这些修改，是否继续？")
    )
      return;
    setSettingsDirty(false);
    setActivePage(next);
  }
  const [draft, setDraft] = useState<DraftTask>({
    inputPath: "",
    outputDir: "",
    mode: "video",
  });
  const [theme, setTheme] = useState(() =>
    localStorage.getItem("videosubtitle-theme") === "dark" ? "dark" : "light",
  );
  const [localError, setLocalError] = useState("");
  const active = sections.find((s) => s.id === page)!;
  const running = tasks.filter((t) =>
    ["running", "queued", "paused"].includes(t.status),
  ).length;
  const completed = tasks.filter((t) => t.status === "completed").length;
  const attention = tasks.filter((t) => t.status === "needs_attention").length;
  const selectedTask = tasks.find((task) => task.id === selectedTaskId);
  const primary = config.llm_profiles.find(
    (s) => s.id === config.translation.primary_profile,
  );
  const services = {
    test: actions.testTranslationService,
    save: actions.saveTranslationService,
    delete: actions.deleteTranslationService,
    setChain: actions.setTranslationServiceChain,
  };
  useEffect(() => localStorage.setItem("videosubtitle-theme", theme), [theme]);

  return (
    <main className="studio" data-theme={theme}>
      <WindowTitleBar />
      <aside className="navigation">
        <a
          className="brand"
          href="#workspace"
          onClick={(e) => {
            e.preventDefault();
            setPage("workspace");
          }}
        >
          <span className="brand-symbol">
            <img src="/videosubtitle-logo.svg" alt="" />
          </span>
          <span>
            VideoSubtitle<small>SUBTITLE STUDIO</small>
          </span>
        </a>
        <div className="nav-caption">创作空间</div>
        <nav aria-label="主导航">
          {sections.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              aria-current={page === id ? "page" : undefined}
              className={page === id ? "selected" : ""}
              onClick={() => setPage(id)}
            >
              <Icon size={19} />
              <span>{label}</span>
              {id === "tasks" && running > 0 ? <b>{running}</b> : null}
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <AudioLines size={20} />
          <strong>单轨识别，专注表达。</strong>
          <p>单音轨 · 自动审校 · 长视频续作</p>
        </div>
        <div className="nav-footer">
          <span
            className={`status-dot ${health?.status === "online" ? "ready" : ""}`}
          />
          <div>
            {health?.status === "online"
              ? "本地引擎已连接"
              : "正在连接本地引擎"}
            <small>
              {health?.version ? `v${health.version}` : "VideoSubtitle"} ·{" "}
              {wsConnected ? "实时同步" : "等待同步"}
            </small>
          </div>
        </div>
      </aside>
      <div className="studio-main">
        <header className="studio-toolbar">
          <span>
            我的工作空间 <ChevronRight size={14} /> <b>{active.label}</b>
          </span>
          <div>
            {isTauri() ? (
              <button
                type="button"
                onClick={() =>
                  void invoke("open_web_ui").catch((e) =>
                    setLocalError(String(e)),
                  )
                }
              >
                <Globe2 size={16} />
                浏览器打开
              </button>
            ) : null}
            <button
              type="button"
              className="icon-button"
              aria-label="切换深浅色主题"
              onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            >
              {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
            </button>
            <button
              type="button"
              className="icon-button"
              aria-label="刷新"
              onClick={actions.refresh}
            >
              <RefreshCw size={18} className={loading ? "spin" : ""} />
            </button>
          </div>
        </header>
        <div className="page-content">
          <div className="page-heading">
            <div>
              <h1>{active.title}</h1>
              <p>{active.description}</p>
            </div>
            <div className="heading-stats">
              <span><b>{running}</b> 处理中</span><span><b>{attention}</b> 待审校</span><span><b>{completed}</b> 已完成</span>
            </div>
          </div>
          {error || localError ? (
            <div className="notice error" role="alert">
              <CircleHelp size={18} />
              <span>{localError || error}</span>
              <button
                onClick={() => {
                  setLocalError("");
                  actions.refresh();
                }}
              >
                重新连接
              </button>
            </div>
          ) : null}
          {page === "workspace" ? (
            <>
              <TranslationWorkspace
                config={config}
                draft={draft}
                setDraft={setDraft}
                task={selectedTask}
                backendUrl={config.backend_url}
                actions={{
                  createTask: async (payload) => {
                    await actions.createTask(payload);
                    setPage("tasks");
                  },
                  pauseTask: actions.pauseTask,
                  resumeTask: actions.resumeTask,
                }}
              />
              <div className="workspace-footnotes">
                <div>
                  <span className="mini-icon">
                    <Workflow size={18} />
                  </span>
                  <div>
                    <small>当前翻译服务</small>
                    <strong>{primary?.name || "尚未配置服务"}</strong>
                  </div>
                  <button
                    aria-label="管理翻译服务"
                    className="icon-button"
                    onClick={() => setPage("services")}
                  >
                    <ArrowUpRight size={18} />
                  </button>
                </div>
                <div>
                  <span className="mini-icon">
                    <Gauge size={18} />
                  </span>
                  <div>
                    <small>当前会话</small>
                    <strong>
                      {running} 个处理中 · {completed} 个已完成
                    </strong>
                  </div>
                  <button
                    aria-label="查看任务与结果"
                    className="icon-button"
                    onClick={() => setPage("tasks")}
                  >
                    <ArrowUpRight size={18} />
                  </button>
                </div>
              </div>
            </>
          ) : null}
          {page === "tasks" ? (
            <>
              <TaskList
                tasks={tasks}
                onPause={actions.pauseTask}
                onResume={actions.resumeTask}
                backendUrl={config.backend_url}
                onCancel={actions.cancelTask}
                onDelete={actions.deleteTask}
                onDownload={actions.downloadArtifact}
                onOpen={(task) => {
                  setSelectedTaskId(task.id);
                  setPage("workspace");
                }}
              />
              <details className="diagnostics">
                <summary>
                  运行日志 <span>{logs.length} 条记录</span>
                </summary>
                <LogPanel
                  logs={logs}
                  recentLogCount={logs.length}
                  onClear={actions.clearLogs}
                />
              </details>
            </>
          ) : null}
          {page === "services" ? (
            <TranslationServiceManager config={config} actions={services} />
          ) : null}
          {page === "settings" ? (
            <>
              <ConfigPanel
                onDirtyChange={setSettingsDirty}
                config={config}
                contentProfile={
                  draft.contentProfile === "jav" ? "jav" : "general"
                }
                setContentProfile={(contentProfile) =>
                  setDraft({ ...draft, contentProfile })
                }
                setConfig={actions.setConfig}
                onSaveGlobal={actions.saveGlobalConfig}
                serviceActions={services}
              />
              <details className="diagnostics">
                <summary>本地模型与运行环境</summary>
                <ModelPanel models={models} />
                <label className="field">
                  <span>当前后端地址</span>
                  <input readOnly value={config.backend_url} />
                </label>
              </details>
            </>
          ) : null}
          <footer className="workspace-footer">
            <span>VideoSubtitle / 本地字幕工作室</span>
            <span>保留原文，忠实表达。</span>
          </footer>
        </div>
      </div>
    </main>
  );
}
