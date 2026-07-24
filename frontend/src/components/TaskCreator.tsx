import { FileText, FilePlus2, FolderOpen, Headphones, Loader2, Video, WandSparkles } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import type { AppConfig, SubtitleTaskRequest } from "../api/types";
import { asrPresets, buildTaskPayload, hasKnownFileExtension, inferTaskMode, languages, pickPath, resolveTaskSettings, resolveWorkflowMode, type DraftTask, type TaskMode } from "../ui/taskHelpers";

const desktop = isTauri();
const acceptedFiles = ".mp4,.mkv,.mov,.avi,.webm,.flv,.wmv,.mp3,.wav,.m4a,.m4s,.aac,.flac,.ogg,.opus,.wma,.aiff,.aif,.srt";

export function TaskCreator({
  config,
  draft,
  setDraft,
  onCreate,
  onCreateUploads,
}: {
  config: AppConfig;
  draft: DraftTask;
  setDraft: (draft: DraftTask) => void;
  onCreate: (payload: SubtitleTaskRequest) => Promise<void>;
  onCreateUploads: (files: File[], payload: SubtitleTaskRequest) => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [dropHint, setDropHint] = useState("拖入视频、音频或 SRT 字幕");
  const [browserFiles, setBrowserFiles] = useState<File[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const resolvedSettings = resolveTaskSettings(config, draft);

  function applyInputPath(path: string, forceInfer = true) {
    const nextPath = path.trim();
    if (!nextPath) {
      setDraft({ ...draft, inputPath: path });
      return;
    }

    const nextMode = forceInfer || hasKnownFileExtension(nextPath) ? inferTaskMode(nextPath, draft.mode) : draft.mode;
    setDraft({ ...draft, inputPath: nextPath, mode: nextMode });
    setDropHint(nextMode === "subtitle" ? "已识别为字幕任务" : nextMode === "audio" ? "已识别为音频任务" : nextMode === "video" ? "已识别为视频任务" : "已识别为批量目录");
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

  function applyBrowserFiles(files: File[]) {
    const selected = draft.mode === "batch" ? files : files.slice(0, 1);
    if (!selected.length) return;
    const nextMode = draft.mode === "batch" ? "batch" : inferTaskMode(selected[0].name, draft.mode);
    setBrowserFiles(selected);
    setDraft({ ...draft, inputPath: selected.map((file) => file.name).join("、"), mode: nextMode });
    setDropHint(selected.length > 1 ? `已选择 ${selected.length} 个文件` : `已选择 ${selected[0].name}`);
  }

  function handleBrowserPick(event: ChangeEvent<HTMLInputElement>) {
    applyBrowserFiles(Array.from(event.target.files ?? []));
    event.target.value = "";
  }

  function handleBrowserDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const files = Array.from(event.dataTransfer.files);
    if (!files.length) {
      return;
    }
    if (!desktop) applyBrowserFiles(files);
  }

  async function submit() {
    if (!draft.inputPath.trim() && !browserFiles.length) {
      return;
    }

    setBusy(true);
    try {
      const payload: SubtitleTaskRequest = buildTaskPayload(config, draft, desktop);
      if (desktop) await onCreate(payload);
      else await onCreateUploads(browserFiles, payload);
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
      <div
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
        onDrop={handleBrowserDrop}
      >
        {draft.mode === "subtitle" ? <FileText size={20} /> : draft.mode === "audio" ? <Headphones size={20} /> : draft.mode === "video" ? <Video size={20} /> : <FolderOpen size={20} />}
        <div>
          <strong>{dropHint}</strong>
          <span>{draft.inputPath ? draft.inputPath : "支持 mp4、mkv、mov、avi、mp3、wav、m4a、m4s、flac、srt；目录会作为批量任务处理"}</span>
        </div>
      </div>
      <div className="segmented">
        {(["video", "audio", "subtitle", "batch"] as TaskMode[]).map((mode) => (
          <button
            key={mode}
            className={draft.mode === mode ? "active" : ""}
            onClick={() => {
              setBrowserFiles([]);
              setDraft({ ...draft, inputPath: "", mode });
            }}
            type="button"
          >
            {mode === "video" ? "视频" : mode === "audio" ? "音频" : mode === "subtitle" ? "字幕" : "批量"}
          </button>
        ))}
      </div>
      <label className="field">
        <span>{draft.mode === "batch" ? "输入目录" : "输入文件"}</span>
        <div className="path-row">
          <input value={draft.inputPath} readOnly={!desktop} onChange={(event) => applyInputPath(event.target.value, false)} placeholder={desktop ? "选择、拖入或输入路径" : "选择或拖入本机文件"} />
          <button className="icon-button" type="button" onClick={async () => {
            if (!desktop) {
              fileInputRef.current?.click();
              return;
            }
            const path = await pickPath(draft.mode === "batch");
            if (path) applyInputPath(path, true);
          }} aria-label="选择输入路径">
            {draft.mode === "batch" ? <FolderOpen size={18} /> : draft.mode === "audio" ? <Headphones size={18} /> : <Video size={18} />}
          </button>
        </div>
      </label>
      <input ref={fileInputRef} className="visually-hidden" type="file" accept={acceptedFiles} multiple={draft.mode === "batch"} onChange={handleBrowserPick} />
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
      {desktop ? <label className="field">
        <span>临时文件位置</span>
        <div className="path-row">
          <input value={draft.outputDir} onChange={(event) => setDraft({ ...draft, outputDir: event.target.value })} placeholder="留空会在输入目录创建“字幕临时文件”" />
          <button className="icon-button" type="button" onClick={async () => {
            const path = await pickPath(true);
            if (path) setDraft({ ...draft, outputDir: path });
          }} aria-label="选择临时文件位置">
            <FolderOpen size={18} />
          </button>
        </div>
      </label> : null}
      <button className="primary-action" type="button" disabled={busy || (!draft.inputPath.trim() && !browserFiles.length)} onClick={submit}>
        {busy ? <Loader2 size={18} className="spin" /> : <WandSparkles size={18} />}
        创建任务
      </button>
    </section>
  );
}
