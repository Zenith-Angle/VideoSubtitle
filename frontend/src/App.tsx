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
  Plus,
  RefreshCw,
  Settings2,
  Sun,
  Workflow,
} from "lucide-react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useBackend } from "./hooks/useBackend";
import { ConfigPanel } from "./components/ConfigPanel";
import { LogPanel } from "./components/LogPanel";
import { ModelPanel } from "./components/ModelPanel";
import { TaskList } from "./components/TaskList";
import { TranslationServiceManager } from "./components/TranslationServiceManager";
import { TranslationWorkspace } from "./components/TranslationWorkspace";
import { WindowTitleBar } from "./components/WindowTitleBar";
import { ConfirmationProvider, useConfirmation } from './components/ConfirmationProvider';
import type { DraftTask } from "./ui/taskHelpers";

type Page = "workspace" | "tasks" | "services" | "settings";
const sections = [
  {
    id: "workspace" as Page,
    label: "工作台",
    icon: LayoutGrid,
    title: "新建字幕任务",
    description: "本地识别、带上下文的直接翻译，输出原文与翻译字幕。",
  },
  {
    id: "tasks" as Page,
    label: "任务与结果",
    icon: FolderClock,
    title: "任务与结果",
    description: "查看当前任务，下载原文与译文，继续处理你的素材。",
  },
  {
    id: "services" as Page,
    label: "翻译服务",
    icon: Workflow,
    title: "翻译服务",
    description:
      "统一管理连接、模型与请求预算。服务失败时，按你设定的顺序切换。",
  },
  {
    id: "settings" as Page,
    label: "处理偏好",
    icon: Settings2,
    title: "处理偏好",
    description:
      "调整语言、语境和术语。保存后对新任务生效，正在处理的任务不受影响。",
  },
];

export function App() {
  return <ConfirmationProvider><AppContent/></ConfirmationProvider>;
}

function AppContent() {
  const confirm = useConfirmation();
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
  const [serviceDirty, setServiceDirty] = useState(false);
  const [subtitleDirty, setSubtitleDirty] = useState<Record<string, boolean>>({});
  const [navigationRevision, setNavigationRevision] = useState(0);
  const [createdTaskId, setCreatedTaskId] = useState<string>();
  const headingRef = useRef<HTMLHeadingElement>(null);
  const onSubtitleDirty = useCallback((id: string, dirty: boolean) => {
    setSubtitleDirty(current => ({ ...current, [id]: dirty }));
  }, []);
  async function canLeave() {
    if (
      page === "settings" &&
      settingsDirty &&
      !await confirm({title: '偏好尚未保存', message: '离开此页会放弃这些修改。', confirmLabel: '放弃修改', cancelLabel: '保留修改'})
    )
      return false;
    if (Object.values(subtitleDirty).some(Boolean) &&
        !await confirm({title: '字幕尚未保存', message: '离开会放弃这些字幕修改。', confirmLabel: '放弃修改', cancelLabel: '保留修改'})) return false;
    if (serviceDirty && !await confirm({title: '服务尚未保存', message: '离开会放弃这些服务修改。', confirmLabel: '放弃修改', cancelLabel: '保留修改'})) return false;
    return true;
  }
  async function setPage(next: Page, newTask = false) {
    if (next === page && !newTask) {
      setNavigationRevision(current => current + 1);
      return true;
    }
    if ((settingsDirty || serviceDirty || Object.values(subtitleDirty).some(Boolean)) && !await canLeave()) return false;
    setSettingsDirty(false);
    setSubtitleDirty({});
    if (newTask) setSelectedTaskId(undefined);
    if (next !== 'tasks') setCreatedTaskId(undefined);
    setActivePage(next);
    setNavigationRevision(current => current + 1);
    return true;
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
  useLayoutEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
    const scrollRoot = document.scrollingElement;
    if (scrollRoot) { scrollRoot.scrollTop = 0; scrollRoot.scrollLeft = 0; }
  }, [page, navigationRevision]);

  return (
    <main className="studio" data-theme={theme}>
      <WindowTitleBar onRequestClose={async () => {
        if (!await canLeave()) return false;
        return !running || await confirm({title: '退出应用', message: `还有 ${running} 个未完成任务。退出会中断处理，已保存的进度可在下次启动后继续。`, confirmLabel: '退出应用', cancelLabel: '继续处理'});
      }}/>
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
          <p>单次识别 · 直接翻译 · 断点续跑</p>
        </div>
        <div className="nav-footer">
          <span
            className={`status-dot ${health?.status === "online" ? "ready" : ""}`}
          />
          <div>
            {health?.status === "online"
              ? "本地引擎已连接"
              : health?.status === 'offline' ? '本地引擎未连接' : "正在连接本地引擎"}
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
            <button type="button" onClick={() => setPage("workspace", true)}><Plus size={16} />新建任务</button>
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
              disabled={loading}
              onClick={actions.refresh}
            >
              <RefreshCw size={18} className={loading ? "spin" : ""} />
            </button>
          </div>
        </header>
        <div className="page-content">
          <div className="page-heading">
            <div>
              <h1 ref={headingRef} tabIndex={-1}>{page === 'workspace' && selectedTask ? selectedTask.input_type === 'batch' ? '批量任务' : '字幕工作区' : active.title}</h1>
              <p>{active.description}</p>
            </div>
            <div className="heading-stats">
              <span><b>{running}</b> 处理中</span><span><b>{attention}</b> 待处理</span><span><b>{completed}</b> 已完成</span>
            </div>
          </div>
          {error || localError ? (
            <div className="notice error" role="alert">
              <CircleHelp size={18} />
              <span>{localError || error}</span>
              <button
                onClick={() => {
                  setLocalError("");
                  actions.clearError();
                  if (health?.status !== 'online') actions.refresh();
                }}
              >
                {health?.status === 'online' ? '关闭提示' : '重新连接'}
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
                onDirtyChange={onSubtitleDirty}
                children={tasks.filter(task => selectedTask?.child_task_ids?.includes(task.id))}
                onOpenChild={async task => {
                  if (await canLeave()) {setSelectedTaskId(task.id); setNavigationRevision(current => current + 1);}
                }}
                backendUrl={config.backend_url}
                actions={{
                  createTask: async (payload) => {
                    const created = await actions.createTask(payload);
                    setCreatedTaskId(created.id);
                    setSelectedTaskId(undefined);
                    await setPage("tasks");
                  },
                  pauseTask: actions.pauseTask,
                  resumeTask: actions.resumeTask,
                  cancelTask: actions.cancelTask,
                  deleteTask: actions.deleteTask,
                  downloadArtifact: actions.downloadArtifact,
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
                createdTaskId={createdTaskId}
                onDirtyChange={onSubtitleDirty}
                onPause={actions.pauseTask}
                onResume={actions.resumeTask}
                backendUrl={config.backend_url}
                onCancel={actions.cancelTask}
                onDelete={actions.deleteTask}
                onDownload={actions.downloadArtifact}
                onOpen={async (task) => {
                  if (await setPage("workspace")) setSelectedTaskId(task.id);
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
            <TranslationServiceManager config={config} actions={services} onDirtyChange={setServiceDirty}/>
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
