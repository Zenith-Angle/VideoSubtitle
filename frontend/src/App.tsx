import { AlertTriangle, CheckCircle2, Globe2, Loader2, Moon, RefreshCw, Sun, TerminalSquare } from "lucide-react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useMemo, useState } from "react";

import { useBackend } from "./hooks/useBackend";
import type { AppConfig } from "./api/types";
import { ConfigPanel } from "./components/ConfigPanel";
import { LogPanel } from "./components/LogPanel";
import { ModelPanel } from "./components/ModelPanel";
import { TaskCreator } from "./components/TaskCreator";
import { TaskList } from "./components/TaskList";
import { WindowTitleBar } from "./components/WindowTitleBar";
import type { DraftTask } from "./ui/taskHelpers";

type ThemeMode = "light" | "dark";
const desktop = isTauri();

export function App() {
  const { config, health, tasks, logs, models, loading, error, wsConnected, actions } = useBackend();
  const [draft, setDraft] = useState<DraftTask>({ inputPath: "", outputDir: "", mode: "video" });
  const [theme, setTheme] = useState<ThemeMode>(() => (localStorage.getItem("videosubtitle-theme") as ThemeMode | null) ?? "light");
  const [webUiOpening, setWebUiOpening] = useState(false);
  const [webUiError, setWebUiError] = useState<string>();
  const recentLogCount = useMemo(() => logs.filter((log) => log.level !== "debug").length, [logs]);

  useEffect(() => {
    localStorage.setItem("videosubtitle-theme", theme);
  }, [theme]);

  async function openWebUi() {
    setWebUiOpening(true);
    setWebUiError(undefined);
    try {
      await invoke("open_web_ui");
    } catch (openError) {
      setWebUiError(openError instanceof Error ? openError.message : String(openError));
    } finally {
      setWebUiOpening(false);
    }
  }

  return (
    <main className="app-shell" data-theme={theme}>
      <WindowTitleBar />
      <header className="topbar">
        <div className="topbar-brand">
          <img className="topbar-brand-logo" src="/videosubtitle-icon.png" alt="" />
          <div className="topbar-brand-copy">
            <span className="eyebrow">VideoSubtitle</span>
            <h1>字幕生成与翻译工作台</h1>
          </div>
        </div>
        <div className="topbar-actions">
          {desktop ? (
            <button className="web-ui-button" type="button" onClick={() => void openWebUi()} disabled={webUiOpening}>
              {webUiOpening ? <Loader2 size={16} className="spin" /> : <Globe2 size={16} />}
              Web UI
            </button>
          ) : null}
          <span className={`connection ${(health?.status ?? "offline").toString()}`}>
            {(health?.status ?? "offline").toString() === "online" ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
            {health?.status ?? "offline"}
          </span>
          <span className={`connection ${wsConnected ? "online" : "offline"}`}>
            <TerminalSquare size={16} />
            WS {wsConnected ? "connected" : "offline"}
          </span>
          <button
            className="theme-toggle"
            type="button"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            aria-label="切换深浅色主题"
          >
            {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
            {theme === "light" ? "深色" : "浅色"}
          </button>
          <button className="icon-button" type="button" onClick={actions.refresh} aria-label="刷新">
            <RefreshCw size={18} className={loading ? "spin" : ""} />
          </button>
        </div>
      </header>

      {error || webUiError ? <div className="banner">{webUiError ?? error}</div> : null}

      <div className="workspace">
        <aside className="left-rail">
          <TaskCreator config={config} draft={draft} setDraft={setDraft} onCreate={actions.createTask} onCreateUploads={actions.createUploadedTasks} />
          <ModelPanel models={models} />
        </aside>
        <section className="center-rail">
          <TaskList tasks={tasks} onPause={actions.pauseTask} onResume={actions.resumeTask} onCancel={actions.cancelTask} onDelete={actions.deleteTask} onDownload={actions.downloadArtifact} />
          <LogPanel logs={logs} recentLogCount={recentLogCount} onClear={actions.clearLogs} />
        </section>
        <aside className="right-rail">
          <ConfigPanel
            config={config}
            contentProfile={draft.contentProfile === "jav" ? "jav" : "general"}
            setContentProfile={(contentProfile) => setDraft({ ...draft, contentProfile })}
            setConfig={actions.setConfig}
            onSaveGlobal={actions.saveGlobalConfig}
            serviceActions={{
              test: actions.testTranslationService,
              save: actions.saveTranslationService,
              delete: actions.deleteTranslationService,
              setChain: actions.setTranslationServiceChain,
            }}
          />
        </aside>
      </div>
    </main>
  );
}
