import { FileText, FilePlus2, FolderOpen, Headphones, Loader2, Video, WandSparkles } from "lucide-react";
import { useEffect, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import type { AppConfig, SubtitleTaskRequest } from "../api/types";
import { asrPresets, buildTaskPayload, hasKnownFileExtension, inferTaskMode, languages, pickPath, resolveTaskSettings, resolveWorkflowMode, type DraftTask, type TaskMode } from "../ui/taskHelpers";
import { LocalPathBrowser } from "./LocalPathBrowser";

const desktop = isTauri();

export function TaskCreator({
  config,
  draft,
  setDraft,
  onCreate,
}: {
  config: AppConfig;
  draft: DraftTask;
  setDraft: (draft: DraftTask) => void;
  onCreate: (payload: SubtitleTaskRequest) => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [picking, setPicking] = useState(false);
  const [pathError, setPathError] = useState<string>();
  const [browserPicker, setBrowserPicker] = useState<{
    directory: boolean;
    initialPath: string;
    target: "input" | "output";
  }>();
  const [dragActive, setDragActive] = useState(false);
  const [dropHint, setDropHint] = useState("拖入视频、音频或 SRT 字幕");
  const resolvedSettings = resolveTaskSettings(config, draft);

  function applyInputPath(path: string, forceInfer = true) {
    setPathError(undefined);
    const nextPath = path.trim();
    if (!nextPath) {
      setDraft({ ...draft, inputPath: path });
      return;
    }

    const nextMode = forceInfer || hasKnownFileExtension(nextPath) ? inferTaskMode(nextPath, draft.mode) : draft.mode;
    setDraft({ ...draft, inputPath: nextPath, mode: nextMode });
    setDropHint(nextMode === "subtitle" ? "已识别为字幕任务" : nextMode === "audio" ? "已识别为音频任务" : nextMode === "video" ? "已识别为视频任务" : "已识别为批量目录");
  }

  async function selectPath(target: "input" | "output", directory: boolean, initialPath: string) {
    if (!desktop) {
      setBrowserPicker({ directory, initialPath, target });
      return;
    }
    setPicking(true);
    setPathError(undefined);
    try {
      const selected = await pickPath(directory);
      if (selected) {
        if (target === "input") applyInputPath(selected, true);
        else setDraft({ ...draft, outputDir: selected });
      }
    } catch (error) {
      setPathError(error instanceof Error ? error.message : String(error));
    } finally {
      setPicking(false);
    }
  }

  useEffect(() => {
    if (!desktop) return undefined;
    let disposed = false;
    let unlisten: (() => void) | undefined;

    try {
      getCurrentWebview()
        .onDragDropEvent((event) => {
          if (event.payload.type === "over") {
            setDragActive(true);
            setDropHint("释放后自动识别任务类型");
            return;
          }

          if (event.payload.type === "drop") {
            setDragActive(false);
            const [path] = event.payload.paths;
            if (path) {
              applyInputPath(path, true);
            }
            return;
          }

          setDragActive(false);
          setDropHint("拖入视频、音频或 SRT 字幕");
        })
        .then((dispose) => {
          if (disposed) {
            dispose();
          } else {
            unlisten = dispose;
          }
        })
        .catch(() => {
          // 浏览器预览环境没有 Tauri 原生拖放事件，保留 HTML5 drop 作为降级入口。
        });
    } catch {
      // getCurrentWebview 在普通浏览器里会同步读取 Tauri metadata；这里必须兜底避免开发预览崩溃。
    }

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [draft]);

  async function submit() {
    if (!draft.inputPath.trim()) {
      return;
    }

    setBusy(true);
    try {
      const payload: SubtitleTaskRequest = buildTaskPayload(config, draft);
      await onCreate(payload);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel task-creator">
      <div className="section-heading">
        <FilePlus2 size={18} />
        <h2>任务创建</h2>
      </div>
      <div className="segmented workflow-segmented" aria-label="工作流模式">
        {(["basic", "advanced"] as const).map((workflowMode) => (
          <button
            key={workflowMode}
            className={resolveWorkflowMode(config, draft) === workflowMode ? "active" : ""}
            onClick={() => setDraft({ ...draft, workflowMode })}
            disabled={workflowMode === "advanced" && draft.mode === "subtitle"}
            type="button"
          >
            {workflowMode === "basic" ? "基础" : "进阶"}
          </button>
        ))}
      </div>
      {desktop ? <div
          className={`drop-zone ${dragActive ? "active" : ""}`}
          onDragEnter={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
        >
          {draft.mode === "subtitle" ? <FileText size={20} /> : draft.mode === "audio" ? <Headphones size={20} /> : draft.mode === "video" ? <Video size={20} /> : <FolderOpen size={20} />}
          <div>
            <strong>{dropHint}</strong>
            <span>{draft.inputPath ? draft.inputPath : "支持 mp4、mkv、mov、avi、mp3、wav、m4a、m4s、flac、srt；目录会作为批量任务处理"}</span>
          </div>
        </div> : null}
      <div className="segmented">
        {(["video", "audio", "subtitle", "batch"] as TaskMode[]).map((mode) => (
          <button
            key={mode}
            className={draft.mode === mode ? "active" : ""}
            onClick={() => {
              setDraft({ ...draft, inputPath: "", mode });
            }}
            type="button"
          >
            {mode === "video" ? "视频" : mode === "audio" ? "音频" : mode === "subtitle" ? "字幕" : "批量"}
          </button>
        ))}
      </div>
      <label className="field">
        <span>{draft.mode === "batch" ? "本机目录路径" : "本机文件路径"}</span>
        <div className="path-row">
          <input value={draft.inputPath} onChange={(event) => applyInputPath(event.target.value, false)} placeholder={draft.mode === "batch" ? "E:\\媒体目录" : "E:\\媒体\\video.mp4"} />
          <button className="icon-button" type="button" disabled={picking} onClick={() => void selectPath(
            "input",
            draft.mode === "batch",
            draft.inputPath,
          )} aria-label={draft.mode === "batch" ? "选择本机目录" : "选择本机文件"} title={draft.mode === "batch" ? "选择本机目录" : "选择本机文件"}>
            {picking ? <Loader2 size={18} className="spin" /> : draft.mode === "batch" ? <FolderOpen size={18} /> : draft.mode === "audio" ? <Headphones size={18} /> : <Video size={18} />}
          </button>
        </div>
        {pathError ? <span className="field-error" role="alert">{pathError}</span> : null}
      </label>
      <div className="task-options">
        <label className="field">
          <span>{resolvedSettings.workflowMode === "advanced" ? "三轨识别主配置" : "ASR Preset"}</span>
          <select
            value={resolvedSettings.asrPreset.value}
            disabled={draft.mode === "subtitle"}
            onChange={(event) => setDraft({ ...draft, asrPreset: event.target.value })}
            aria-label={resolvedSettings.workflowMode === "advanced" ? "任务三轨识别主配置" : "任务 ASR Preset"}
          >
            {asrPresets.map((preset) => <option key={preset.value} value={preset.value}>{preset.label}</option>)}
          </select>
        </label>
        <label className="field">
          <span>识别语言</span>
          <select
            value={resolvedSettings.sourceLanguage}
            onChange={(event) => setDraft({ ...draft, sourceLanguage: event.target.value })}
            aria-label="任务识别语言"
          >
            {languages.map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}
          </select>
        </label>
      </div>
      <label className="field">
        <span>临时文件位置</span>
        <div className="path-row">
          <input value={draft.outputDir} onChange={(event) => setDraft({ ...draft, outputDir: event.target.value })} placeholder="留空会在输入目录创建“字幕临时文件”" />
          <button className="icon-button" type="button" disabled={picking} onClick={() => void selectPath(
            "output",
            true,
            draft.outputDir,
          )} aria-label="选择临时文件位置" title="选择临时文件位置">
            {picking ? <Loader2 size={18} className="spin" /> : <FolderOpen size={18} />}
          </button>
        </div>
      </label>
      <button className="primary-action" type="button" disabled={busy || !draft.inputPath.trim()} onClick={submit}>
        {busy ? <Loader2 size={18} className="spin" /> : <WandSparkles size={18} />}
        创建任务
      </button>
      {browserPicker ? <LocalPathBrowser
        backendUrl={config.backend_url}
        directory={browserPicker.directory}
        initialPath={browserPicker.initialPath}
        onClose={() => setBrowserPicker(undefined)}
        onSelect={(path) => {
          if (browserPicker.target === "input") applyInputPath(path, true);
          else setDraft({ ...draft, outputDir: path });
          setBrowserPicker(undefined);
        }}
      /> : null}
    </section>
  );
}
