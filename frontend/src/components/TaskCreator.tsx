import { FilePlus2, FolderOpen, Loader2, WandSparkles } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import type { AppConfig, SubtitleTaskRequest } from "../api/types";
import {
  asrPresets,
  buildTaskPayload,
  hasKnownFileExtension,
  inferTaskMode,
  languages,
  pickPath,
  resolveTaskSettings,
  type DraftTask,
} from "../ui/taskHelpers";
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
  const pathRef = useRef<HTMLInputElement>(null);
  useLayoutEffect(() => {
    if (pathError && !busy && !picking) {
      pathRef.current?.focus({preventScroll: true});
      const scrollRoot = document.scrollingElement;
      if (pathRef.current && scrollRoot) {
        scrollRoot.scrollTop = Math.max(0, scrollRoot.scrollTop + pathRef.current.getBoundingClientRect().top - window.innerHeight / 2);
      }
    }
  }, [pathError, busy, picking]);
  const resolvedSettings = resolveTaskSettings(config, draft);

  function applyInputPath(path: string, forceInfer = true, directory = false) {
    setPathError(undefined);
    const nextPath = path.trim().replace(/^"(.*)"$/, "$1");
    if (!nextPath) {
      setDraft({ ...draft, inputPath: path });
      return;
    }

    const nextMode =
      directory || (!forceInfer && draft.mode === "batch")
        ? "batch"
        : forceInfer || hasKnownFileExtension(nextPath)
          ? inferTaskMode(nextPath, draft.mode)
          : draft.mode;
    setDraft({ ...draft, inputPath: nextPath, mode: nextMode });
  }

  async function selectPath(
    target: "input" | "output",
    directory: boolean,
    initialPath: string,
  ) {
    if (!desktop) {
      setBrowserPicker({ directory, initialPath, target });
      return;
    }
    setPicking(true);
    setPathError(undefined);
    try {
      const selected = await pickPath(directory);
      if (selected) {
        if (target === "input") applyInputPath(selected, true, directory);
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
    setPathError(undefined);
    try {
      const payload: SubtitleTaskRequest = buildTaskPayload(config, draft);
      await onCreate(payload);
    } catch (error) {
      setPathError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="import-card">
      <fieldset disabled={busy} aria-label="字幕任务设置" className="task-input-fields">
      <div className="card-heading">
        <div>
          <h2>从一份素材开始</h2>
        </div>
        <div className="segmented" aria-label="导入范围">
          <button
            type="button"
            className={draft.mode !== "batch" ? "active" : ""}
            onClick={() => setDraft({ ...draft, mode: "video", inputPath: "" })}
          >
            单个文件
          </button>
          <button
            type="button"
            className={draft.mode === "batch" ? "active" : ""}
            onClick={() => setDraft({ ...draft, mode: "batch", inputPath: "" })}
          >
            批量目录
          </button>
        </div>
      </div>
      <div className={`import-zone ${dragActive ? "active" : ""}`}>
        <div className="import-glyph">
          <FilePlus2 size={32} strokeWidth={1.4} />
        </div>
        <h3>
          {draft.inputPath
            ? draft.inputPath.split(/[\\/]/).pop()
            : desktop
              ? "拖入素材，或选择文件"
              : "选择本机素材，开始制作字幕"}
        </h3>
        <p>
          {draft.mode === "batch"
            ? "扫描目录中的视频、音频和 SRT，逐个生成字幕。"
            : "支持视频、音频和 SRT 字幕，自动识别素材类型。"}
        </p>
        <button
          type="button"
          className="button-secondary"
          disabled={picking}
          onClick={() =>
            void selectPath("input", draft.mode === "batch", draft.inputPath)
          }
        >
          {picking ? (
            <Loader2 size={17} className="spin" />
          ) : (
            <FolderOpen size={17} />
          )}
          {draft.mode === "batch" ? "选择本机目录" : "选择本机文件"}
        </button>
        <div className="format-list">
          <span>MP4 / MKV / MOV</span>
          <span>WAV / MP3 / FLAC</span>
          <span>SRT</span>
        </div>
      </div>
      <label className="field input-path">
        <span>
          {draft.mode === "batch" ? "本机目录路径" : "本机文件路径"}
          <small>也可以直接粘贴路径</small>
        </span>
        <input
          aria-label={draft.mode === "batch" ? "本机目录路径" : "本机文件路径"}
          ref={pathRef}
          aria-invalid={!!pathError}
          aria-describedby={pathError ? 'task-path-error' : undefined}
          value={draft.inputPath}
          onChange={(event) => applyInputPath(event.target.value, false)}
          placeholder={
            draft.mode === "batch" ? "E:\\媒体目录" : "E:\\媒体\\video.mp4"
          }
        />
      </label>
      {pathError ? (
        <div id="task-path-error" className="notice error" role="alert">
          {pathError}
        </div>
      ) : null}
      <div className="import-settings">
        <div className="card-heading">
          <div>
            <h2>本次处理</h2>
          </div>
          <span className="subtle-badge">
            {draft.mode === "subtitle" ? "已有字幕 · 跳过识别" : "单条识别主线"}
          </span>
        </div>
        <div className="form-grid three">
          <label className="field">
            <span>识别模型</span>
            <select
              aria-label="任务 ASR Preset"
              value={resolvedSettings.asrPreset.value}
              disabled={draft.mode === "subtitle"}
              onChange={(e) =>
                setDraft({ ...draft, asrPreset: e.target.value })
              }
            >
              {asrPresets.map((p) => (
                <option value={p.value} key={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
            {resolvedSettings.asrRecommendation ? (
              <small className="field-hint">{resolvedSettings.asrRecommendation}</small>
            ) : null}
          </label>
          <label className="field">
            <span>原文语言</span>
            <select
              aria-label="任务识别语言"
              value={resolvedSettings.sourceLanguage}
              onChange={(e) =>
                setDraft({ ...draft, sourceLanguage: e.target.value })
              }
            >
              {languages.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>内容语境</span>
            <select
              aria-label="内容语境"
              value={draft.contentProfile || "general"}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  contentProfile: e.target.value as "general" | "jav",
                })
              }
            >
              <option value="general">通用对白</option>
              <option value="jav">JAV 对白</option>
            </select>
          </label>
        </div>
        <details className="import-output">
          <summary>
            输出与中间文件 <span>最终字幕保存在素材旁</span>
          </summary>
          <label className="field">
            <span>临时文件位置</span>
            <div className="path-row">
              <input
                value={draft.outputDir}
                onChange={(e) =>
                  setDraft({ ...draft, outputDir: e.target.value })
                }
                placeholder="留空会在输入目录创建“字幕临时文件”"
              />
              <button
                type="button"
                className="icon-button"
                aria-label="选择临时文件位置"
                onClick={() => void selectPath("output", true, draft.outputDir)}
              >
                <FolderOpen size={17} />
              </button>
            </div>
          </label>
          <p className="field-hint">
            完整识别结果和有效译文自动保存。中断后重新提交素材即可续作，无须重新识别已完成的内容。
          </p>
        </details>
      </div>
      <div className="import-footer">
        <div>
          <strong>
            {config.translation.enabled
              ? `输出${languages.find((l) => l.value === config.translation.target_language)?.label || config.translation.target_language}字幕`
              : "仅生成原文字幕"}
          </strong>
          <span>
            {config.translation.enabled
              ? "直接翻译 → 排版 → 字幕导出"
              : "远程翻译已关闭，可在处理偏好中开启"}
          </span>
        </div>
        <button
          className="primary-action"
          type="button"
          disabled={busy || !draft.inputPath.trim()}
          onClick={submit}
        >
          {busy ? (
            <Loader2 size={18} className="spin" />
          ) : (
            <WandSparkles size={18} />
          )}
          {busy ? '正在创建…' : '创建任务'}
        </button>
      </div>
      </fieldset>
      {browserPicker ? (
        <LocalPathBrowser
          backendUrl={config.backend_url}
          directory={browserPicker.directory}
          initialPath={browserPicker.initialPath}
          onClose={() => setBrowserPicker(undefined)}
          onSelect={(path) => {
            if (browserPicker.target === "input")
              applyInputPath(path, true, browserPicker.directory);
            else setDraft({ ...draft, outputDir: path });
            setBrowserPicker(undefined);
          }}
        />
      ) : null}
    </section>
  );
}
