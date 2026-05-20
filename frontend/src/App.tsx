import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  FileText,
  FilePlus2,
  FolderOpen,
  Headphones,
  Loader2,
  Moon,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Save,
  Settings2,
  Square,
  Sun,
  TerminalSquare,
  Trash2,
  Video,
  WandSparkles,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { useBackend } from "./hooks/useBackend";
import type { AppConfig, LlmProfile, ModelStatus, SubtitleTaskRequest, TaskRecord, TaskStatus } from "./api/types";

type TaskMode = "video" | "audio" | "subtitle" | "batch";
type ThemeMode = "light" | "dark";

interface DraftTask {
  inputPath: string;
  outputDir: string;
  mode: TaskMode;
}

const asrPresets = [
  { value: "large-v3-turbo", label: "large-v3-turbo", engine: "faster-whisper", model: "large-v3-turbo" },
  { value: "sensevoice-optimized", label: "sensevoice-optimized", engine: "sensevoice", model: "sensevoice" },
  { value: "whisperx-silero-optimized", label: "whisperx-silero-optimized", engine: "whisperx", model: "large-v3-turbo" },
];
const visibleModelKeys = new Set([
  "large-v3-turbo",
  "sensevoice-optimized",
  "whisperx-silero-optimized",
  "nllb-200-distilled-600m-ct2",
  "opus-mt-ja-zh-ct2",
]);
const videoExtensions = new Set([".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"]);
const audioExtensions = new Set([".mp3", ".wav", ".m4a", ".m4s", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"]);
const subtitleExtensions = new Set([".srt"]);
const languages = [
  { value: "auto", label: "自动" },
  { value: "en", label: "英语" },
  { value: "ja", label: "日语" },
  { value: "zh", label: "中文" },
  { value: "ko", label: "韩语" },
];

function statusLabel(status?: string) {
  const map: Record<string, string> = {
    queued: "排队中",
    running: "运行中",
    paused: "已暂停",
    completed: "已完成",
    failed: "失败",
    cancelled: "已取消",
  };
  return map[status ?? ""] ?? status ?? "未知";
}

function extensionOf(path: string) {
  const normalized = path.trim().toLowerCase();
  const fileName = normalized.split(/[\\/]/).pop() ?? normalized;
  const dotIndex = fileName.lastIndexOf(".");
  return dotIndex > 0 ? fileName.slice(dotIndex) : "";
}

function inferTaskMode(path: string, fallback: TaskMode = "batch"): TaskMode {
  const extension = extensionOf(path);
  if (subtitleExtensions.has(extension)) {
    return "subtitle";
  }
  if (videoExtensions.has(extension)) {
    return "video";
  }
  if (audioExtensions.has(extension)) {
    return "audio";
  }
  return fallback;
}

function hasKnownFileExtension(path: string) {
  const extension = extensionOf(path);
  return videoExtensions.has(extension) || audioExtensions.has(extension) || subtitleExtensions.has(extension);
}

function modelFallback(models: ModelStatus[]) {
  const visibleModels = models.filter((model) => visibleModelKeys.has(model.key));
  if (visibleModels.length) {
    return visibleModels;
  }

  return [
    { key: "large-v3-turbo", label: "large-v3-turbo", available: false, detail: "等待后端返回状态" },
    { key: "sensevoice-optimized", label: "SenseVoice 优化版", available: false, detail: "等待后端返回状态" },
    { key: "whisperx-silero-optimized", label: "WhisperX Silero 优化版", available: false, detail: "等待后端返回状态" },
    { key: "nllb-200-distilled-600m-ct2", label: "NLLB 200 CT2", available: false, detail: "等待后端返回状态" },
    { key: "opus-mt-ja-zh-ct2", label: "OPUS MT JA-ZH CT2", available: false, detail: "等待后端返回状态" },
  ];
}

function resolveAsrPreset(config: AppConfig) {
  const preset = config.asr.preset || config.asr.asr_preset || config.asr.model || "large-v3-turbo";
  return asrPresets.find((item) => item.value === preset) ?? asrPresets[0];
}

async function pickPath(directory: boolean): Promise<string | undefined> {
  try {
    const selected = await open({
      directory,
      multiple: false,
      title: directory ? "选择目录" : "选择媒体或字幕文件",
      filters: directory
        ? undefined
        : [
            { name: "媒体与字幕", extensions: ["mp4", "mkv", "mov", "avi", "webm", "flv", "wmv", "mp3", "wav", "m4a", "m4s", "aac", "flac", "ogg", "opus", "wma", "aiff", "aif", "srt"] },
            { name: "所有文件", extensions: ["*"] },
          ],
    });
    return typeof selected === "string" ? selected : undefined;
  } catch {
    // 浏览器预览没有 Tauri dialog，此处保留手动输入路径的可用性。
    return window.prompt(directory ? "输入目录路径" : "输入文件路径") ?? undefined;
  }
}

function clampProgress(value?: number) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, value));
}

function formatSeconds(value?: number | null) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "--:--";
  }
  const totalSeconds = Math.max(0, Math.floor(value));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) {
    return `${hours}:${minutes.toString().padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`;
  }
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

function stageLabel(stage?: string) {
  const map: Record<string, string> = {
    pending: "准备中",
    extracting_audio: "提取音频",
    transcribing: "字幕识别",
    post_processing: "整理字幕",
    writing_original: "写入原文",
    translating: "字幕翻译",
    writing_translated: "写入译文",
    cleaning: "清理临时文件",
    finished: "已完成",
    failed: "失败",
    cancelled: "已取消",
    paused: "已暂停",
    batch: "批量处理",
  };
  return map[stage ?? ""] ?? stage ?? "等待中";
}

function taskStageDetail(task: TaskRecord, stageProgress: number, overallProgress: number) {
  if (task.stage === "translating" && task.total_segments) {
    return `${task.translated_count ?? 0}/${task.total_segments} 条`;
  }
  if (task.stage === "transcribing") {
    if (task.duration_seconds) {
      return `${stageProgress}% · ${formatSeconds(task.processed_seconds)}/${formatSeconds(task.duration_seconds)}`;
    }
    return `${stageProgress}% · 等待时间轴`;
  }
  if (task.stage === "batch" && task.message) {
    return task.message;
  }
  return `${stageProgress}% 当前阶段 · ${overallProgress}% 总进度`;
}

function taskProgressCaption(task: TaskRecord, overallProgress: number) {
  if (task.stage === "transcribing" && task.duration_seconds) {
    return `对白识别已处理 ${formatSeconds(task.processed_seconds)} / ${formatSeconds(task.duration_seconds)}`;
  }
  if (task.stage === "translating" && task.total_segments) {
    return `翻译 ${task.translated_count ?? 0} / ${task.total_segments} 条`;
  }
  return `总进度 ${overallProgress}%`;
}

function TaskCreator({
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
  const [dragActive, setDragActive] = useState(false);
  const [dropHint, setDropHint] = useState("拖入视频、音频或 SRT 字幕");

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

  function handleBrowserDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files.item(0);
    if (!file) {
      return;
    }

    const path = "path" in file && typeof file.path === "string" ? file.path : file.name;
    applyInputPath(path, true);
    if (!("path" in file)) {
      setDropHint("浏览器预览只能读取文件名，请在桌面版中拖放以获取完整路径");
    }
  }

  async function submit() {
    if (!draft.inputPath.trim()) {
      return;
    }

    setBusy(true);
    try {
      const asrPreset = resolveAsrPreset(config);
      await onCreate({
        input_path: draft.inputPath.trim(),
        output_dir: draft.outputDir.trim() || undefined,
        kind: draft.mode,
        source_language: config.translation.source_language,
        target_language: config.translation.target_language,
        asr_preset: asrPreset.value,
        asr_engine: asrPreset.engine,
        asr_model: asrPreset.model,
        translation_profile: config.translation.primary_profile,
        fallback_chain: config.translation.fallback_chain,
      });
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
            onClick={() => setDraft({ ...draft, mode })}
            type="button"
          >
            {mode === "video" ? "视频" : mode === "audio" ? "音频" : mode === "subtitle" ? "字幕" : "批量"}
          </button>
        ))}
      </div>
      <label className="field">
        <span>{draft.mode === "batch" ? "输入目录" : "输入文件"}</span>
        <div className="path-row">
          <input value={draft.inputPath} onChange={(event) => applyInputPath(event.target.value, false)} placeholder="选择、拖入或输入路径" />
          <button className="icon-button" type="button" onClick={async () => {
            const path = await pickPath(draft.mode === "batch");
            if (path) applyInputPath(path, true);
          }} aria-label="选择输入路径">
            {draft.mode === "batch" ? <FolderOpen size={18} /> : draft.mode === "audio" ? <Headphones size={18} /> : <Video size={18} />}
          </button>
        </div>
      </label>
      <label className="field">
        <span>输出目录</span>
        <div className="path-row">
          <input value={draft.outputDir} onChange={(event) => setDraft({ ...draft, outputDir: event.target.value })} placeholder="留空则由后端自动推导" />
          <button className="icon-button" type="button" onClick={async () => {
            const path = await pickPath(true);
            if (path) setDraft({ ...draft, outputDir: path });
          }} aria-label="选择输出目录">
            <FolderOpen size={18} />
          </button>
        </div>
      </label>
      <button className="primary-action" type="button" disabled={busy || !draft.inputPath.trim()} onClick={submit}>
        {busy ? <Loader2 size={18} className="spin" /> : <WandSparkles size={18} />}
        创建任务
      </button>
    </section>
  );
}

function TaskList({
  tasks,
  onPause,
  onResume,
  onCancel,
  onDelete,
}: {
  tasks: TaskRecord[];
  onPause: (taskId: string) => Promise<void>;
  onResume: (taskId: string) => Promise<void>;
  onCancel: (taskId: string) => Promise<void>;
  onDelete: (taskId: string) => Promise<void>;
}) {
  return (
    <section className="panel task-list">
      <div className="section-heading">
        <Activity size={18} />
        <h2>任务进度</h2>
      </div>
      <div className="task-stack">
        {tasks.length === 0 ? (
          <div className="empty-state">暂无任务</div>
        ) : (
          tasks.map((task) => {
            const overallProgress = clampProgress(task.overall_progress ?? task.progress);
            const stageProgress = clampProgress(task.stage_progress ?? task.progress);
            const status = task.status as TaskStatus;
            return (
              <article className="task-row" key={task.id}>
                <div className="task-row-header">
                  <div>
                    <strong>{task.name || task.input_path || task.id}</strong>
                    <span>{task.stage_detail || task.message || stageLabel(task.stage)}</span>
                  </div>
                  <span className={`status ${status}`}>{statusLabel(task.status)}</span>
                </div>
                <div className="progress-meta">
                  <span>{stageLabel(task.stage)}</span>
                  <strong>{taskStageDetail(task, stageProgress, overallProgress)}</strong>
                </div>
                <div className="progress-line">
                  <div style={{ width: `${stageProgress}%` }} />
                </div>
                <div className="overall-progress-line">
                  <div style={{ width: `${overallProgress}%` }} />
                </div>
                <div className="progress-caption">{taskProgressCaption(task, overallProgress)}</div>
                <div className="task-actions">
                  <button type="button" onClick={() => onPause(task.id)} disabled={status !== "running"}>
                    <Pause size={16} />
                    暂停
                  </button>
                  <button type="button" onClick={() => onResume(task.id)} disabled={status !== "paused"}>
                    <Play size={16} />
                    恢复
                  </button>
                  <button type="button" onClick={() => onCancel(task.id)} disabled={["completed", "failed", "cancelled"].includes(status)}>
                    <Square size={16} />
                    取消
                  </button>
                  <button type="button" className="delete-btn" onClick={() => onDelete(task.id)} disabled={["running", "paused"].includes(status)}>
                    <Trash2 size={16} />
                    删除
                  </button>
                </div>
              </article>
            );
          })
        )}
      </div>
    </section>
  );
}

function LogPanel({
  logs,
  recentLogCount,
  onClear,
}: {
  logs: ReturnType<typeof useBackend>["logs"];
  recentLogCount: number;
  onClear: () => Promise<void>;
}) {
  const [clearing, setClearing] = useState(false);

  async function clearLogs() {
    setClearing(true);
    try {
      await onClear();
    } finally {
      setClearing(false);
    }
  }

  return (
    <section className="panel log-panel">
      <div className="section-heading log-heading">
        <TerminalSquare size={18} />
        <h2>日志</h2>
        <span>{recentLogCount}</span>
        <button className="log-clear-button" type="button" onClick={clearLogs} disabled={clearing || logs.length === 0}>
          {clearing ? <Loader2 size={14} className="spin" /> : <Trash2 size={14} />}
          清除
        </button>
      </div>
      <div className="log-stream">
        {logs.length === 0 ? (
          <div className="empty-state">等待后端日志</div>
        ) : (
          logs.map((log, index) => (
            <div className={`log-line ${log.level}`} key={`${log.time}-${index}`}>
              <span>{log.time ? new Date(log.time).toLocaleTimeString() : "--:--:--"}</span>
              <strong>{log.level}</strong>
              <p>
                {log.logger ? <em>{log.logger}</em> : null}
                {log.task_id ? <em>{log.task_id.slice(0, 8)}</em> : null}
                {log.message}
              </p>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function ConfigPanel({
  config,
  setConfig,
  onSave,
}: {
  config: AppConfig;
  setConfig: (config: AppConfig) => void;
  onSave: (config: AppConfig) => Promise<void>;
}) {
  const [saving, setSaving] = useState(false);
  const [profileDrafts, setProfileDrafts] = useState<LlmProfile[]>(config.llm_profiles);
  const [profileDraftDirty, setProfileDraftDirty] = useState(false);
  const [expandedProfiles, setExpandedProfiles] = useState<Set<string>>(new Set());
  const [visibleKeys, setVisibleKeys] = useState<Set<string>>(new Set());
  const savingImmediateRef = useRef(false);
  const pendingImmediateConfigRef = useRef<AppConfig | null>(null);

  useEffect(() => {
    if (!profileDraftDirty) {
      setProfileDrafts(config.llm_profiles);
    }
  }, [config.llm_profiles, profileDraftDirty]);

  async function persistImmediateConfig(nextConfig: AppConfig) {
    pendingImmediateConfigRef.current = nextConfig;
    if (savingImmediateRef.current) {
      return;
    }

    savingImmediateRef.current = true;
    try {
      while (pendingImmediateConfigRef.current) {
        const pending = pendingImmediateConfigRef.current;
        pendingImmediateConfigRef.current = null;
        await onSave(pending).catch((error) => {
          console.error("即时保存配置失败", error);
        });
      }
    } finally {
      savingImmediateRef.current = false;
    }
  }

  function toggleProfileExpand(id: string) {
    setExpandedProfiles((current) => {
      const next = new Set(current);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  function toggleKeyVisible(id: string) {
    setVisibleKeys((current) => {
      const next = new Set(current);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  function updateProfile(id: string, patch: Partial<LlmProfile>) {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => {
      return current.map((profile) => (profile.id === id ? { ...profile, ...patch } : profile));
    });
  }

  function moveFallback(index: number, direction: -1 | 1) {
    const chain = [...config.translation.fallback_chain];
    const target = index + direction;
    if (target < 0 || target >= chain.length) {
      return;
    }
    [chain[index], chain[target]] = [chain[target], chain[index]];
    const nextConfig = { ...config, translation: { ...config.translation, fallback_chain: chain } };
    setConfig(nextConfig);
    void persistImmediateConfig(nextConfig);
  }

  function updateAsrPreset(value: string) {
    const preset = asrPresets.find((item) => item.value === value) ?? asrPresets[0];
    const nextConfig = {
      ...config,
      asr: {
        ...config.asr,
        // 只让用户选择 preset，同时继续写入旧字段，兼容当前后端配置和任务接口。
        preset: preset.value,
        asr_preset: preset.value,
        engine: preset.engine,
        model: preset.model,
      },
    };
    setConfig(nextConfig);
    void persistImmediateConfig(nextConfig);
  }

  function addFallback(id: string) {
    if (!id || config.translation.fallback_chain.includes(id) || id === config.translation.primary_profile) {
      return;
    }
    const nextConfig = {
      ...config,
      translation: {
        ...config.translation,
        fallback_chain: [...config.translation.fallback_chain, id],
      },
    };
    setConfig(nextConfig);
    void persistImmediateConfig(nextConfig);
  }

  function addProfile() {
    const baseId = `profile-${Date.now()}`;
    setProfileDraftDirty(true);
    setProfileDrafts((current) => {
      return [
        ...current,
        {
          id: baseId,
          name: "新 Profile",
          provider: "openai-completions",
          api: "openai-completions",
          model: "",
          api_key: "",
          base_url: "https://api.deepseek.com",
          region: "",
          thinking: "disabled",
          reasoning_effort: "",
          timeout: 60,
          system_prompt: "",
          enabled: false,
        },
      ];
    });
  }

  function removeProfile(id: string) {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => current.filter((profile) => profile.id !== id));
  }

  function reconcileTranslationForProfiles(profiles: LlmProfile[]) {
    const profileIds = new Set(profiles.map((profile) => profile.id));
    return {
      ...config.translation,
      // Profile 删除只有保存 LLM 配置后才落到父级配置，此处同步清理已不存在的引用。
      primary_profile: profileIds.has(config.translation.primary_profile) ? config.translation.primary_profile : "",
      fallback_chain: config.translation.fallback_chain.filter((id) => profileIds.has(id)),
    };
  }

  function applyProfileDraftsToConfig() {
    return {
      ...config,
      llm_profiles: profileDrafts,
      translation: reconcileTranslationForProfiles(profileDrafts),
    };
  }

  function updateImmediateConfig(producer: (current: AppConfig) => AppConfig) {
    const nextConfig = producer(config);
    setConfig(nextConfig);
    void persistImmediateConfig(nextConfig);
  }

  function updatePrimaryProfile(id: string) {
    updateImmediateConfig((current) => ({
      ...current,
      translation: {
        ...current.translation,
        primary_profile: id,
        fallback_chain: current.translation.fallback_chain.filter((item) => item !== id),
      },
    }));
  }

  function removeFallback(id: string) {
    updateImmediateConfig((current) => ({
      ...current,
      translation: {
        ...current.translation,
        fallback_chain: current.translation.fallback_chain.filter((item) => item !== id),
      },
    }));
  }

  function updateBackendUrl(value: string) {
    updateImmediateConfig((current) => ({ ...current, backend_url: value }));
  }

  function updateModelDir(value: string) {
    updateImmediateConfig((current) => ({ ...current, paths: { ...current.paths, model_dir: value } }));
  }

  function updateSourceLanguage(value: string) {
    updateImmediateConfig((current) => ({ ...current, translation: { ...current.translation, source_language: value } }));
  }

  function updateTargetLanguage(value: string) {
    updateImmediateConfig((current) => ({ ...current, translation: { ...current.translation, target_language: value } }));
  }

  function updateTranslationEnabled(value: boolean) {
    updateImmediateConfig((current) => ({ ...current, translation: { ...current.translation, enabled: value } }));
  }

  async function save() {
    setSaving(true);
    try {
      const nextConfig = applyProfileDraftsToConfig();
      await onSave(nextConfig);
      setProfileDraftDirty(false);
      setProfileDrafts(nextConfig.llm_profiles);
    } finally {
      setSaving(false);
    }
  }

  const unusedFallbacks = config.llm_profiles.filter(
    (profile) => profile.id !== config.translation.primary_profile && !config.translation.fallback_chain.includes(profile.id),
  );

  const committedProfileIds = useMemo(() => new Set(config.llm_profiles.map((profile) => profile.id)), [config.llm_profiles]);

  const providerLabels: Record<string, string> = {
    local_ct2: "本地 CT2",
    openai_compatible: "OpenAI ChatCompletions",
    "openai-completions": "OpenAI ChatCompletions",
  };

  function needsApiKey(provider: string) {
    return provider === "openai_compatible" || provider === "openai-completions";
  }

  function needsBaseUrl(provider: string) {
    return provider === "openai_compatible" || provider === "openai-completions";
  }

  function needsSystemPrompt(provider: string) {
    return provider === "openai_compatible" || provider === "openai-completions";
  }

  function supportsThinking(provider: string) {
    return provider === "openai_compatible" || provider === "openai-completions";
  }

  return (
    <section className="panel config-panel">
      <div className="section-heading">
        <Settings2 size={18} />
        <h2>配置</h2>
      </div>
      <div className="config-grid">
        <label className="field">
          <span>后端地址</span>
          <input value={config.backend_url} onChange={(event) => updateBackendUrl(event.target.value)} />
        </label>
        <label className="field">
          <span>模型目录</span>
          <input value={config.paths.model_dir} onChange={(event) => updateModelDir(event.target.value)} />
        </label>
        <label className="field">
          <span>ASR Preset</span>
          <select value={resolveAsrPreset(config).value} onChange={(event) => updateAsrPreset(event.target.value)}>
            {asrPresets.map((preset) => (
              <option key={preset.value} value={preset.value}>{preset.label}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>源语言</span>
          <select value={config.translation.source_language} onChange={(event) => updateSourceLanguage(event.target.value)}>
            {languages.map((language) => (
              <option key={language.value} value={language.value}>{language.label}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>目标语言</span>
          <select value={config.translation.target_language} onChange={(event) => updateTargetLanguage(event.target.value)}>
            {languages.filter((language) => language.value !== "auto").map((language) => (
              <option key={language.value} value={language.value}>{language.label}</option>
            ))}
          </select>
        </label>
        <label className="field switch-field">
          <span>是否翻译</span>
          <input
            type="checkbox"
            checked={config.translation.enabled}
            onChange={(event) => updateTranslationEnabled(event.target.checked)}
          />
        </label>
      </div>

      <div className="fallback-editor">
        <div className="subheading">翻译回退链</div>
        <label className="field">
          <span>主翻译</span>
          <select
            value={config.translation.primary_profile}
            onChange={(event) => updatePrimaryProfile(event.target.value)}
          >
            {config.llm_profiles.map((profile) => (
              <option key={profile.id} value={profile.id}>{profile.name}</option>
            ))}
          </select>
        </label>
        <div className="fallback-list">
          {config.translation.fallback_chain.map((id, index) => {
            const profile = config.llm_profiles.find((item) => item.id === id);
            return (
              <div className="fallback-row" key={id}>
                <span>{index + 1}</span>
                <strong>{profile?.name ?? id}</strong>
                <button className="icon-button" type="button" onClick={() => moveFallback(index, -1)} aria-label="上移">
                  <ChevronUp size={16} />
                </button>
                <button className="icon-button" type="button" onClick={() => moveFallback(index, 1)} aria-label="下移">
                  <ChevronDown size={16} />
                </button>
                <button
                  type="button"
                  onClick={() => removeFallback(id)}
                >
                  移除
                </button>
              </div>
            );
          })}
        </div>
        <select value="" onChange={(event) => addFallback(event.target.value)}>
          <option value="">添加 fallback</option>
          {unusedFallbacks.map((profile) => (
            <option key={profile.id} value={profile.id}>{profile.name}</option>
          ))}
        </select>
      </div>

      <div className="profile-list">
        <div className="list-header">
          <div className="subheading">LLM 翻译 Profile</div>
          <button className="add-profile-btn" type="button" onClick={addProfile}>
            <Plus size={16} />
            新增
          </button>
        </div>
        {profileDrafts.map((profile) => {
          const expanded = expandedProfiles.has(profile.id);
          const keyVisible = visibleKeys.has(profile.id);
          return (
            <div className="profile-card" key={profile.id}>
              <div className="profile-card-header" onClick={() => toggleProfileExpand(profile.id)}>
                <div className="profile-card-summary">
                  <span className="provider-badge">{providerLabels[profile.provider] ?? profile.provider}</span>
                  <strong>{profile.name}</strong>
                  <span className="profile-model-hint">{profile.model || "未设置模型"}</span>
                  {!committedProfileIds.has(profile.id) ? <span className="profile-model-hint">未保存</span> : null}
                </div>
                <div className="profile-card-actions">
                  <label className="toggle" onClick={(event) => event.stopPropagation()}>
                    <input
                      type="checkbox"
                      checked={profile.enabled}
                      onChange={(event) => updateProfile(profile.id, { enabled: event.target.checked })}
                    />
                    {profile.enabled ? "已启用" : "停用"}
                  </label>
                  <button className="icon-button" type="button" onClick={(event) => { event.stopPropagation(); removeProfile(profile.id); }} aria-label="删除 Profile">
                    <Trash2 size={14} />
                  </button>
                  {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </div>
              </div>
              {expanded ? (
                <div className="profile-card-body">
                  <label className="field">
                    <span>名称</span>
                    <input value={profile.name} onChange={(event) => updateProfile(profile.id, { name: event.target.value })} />
                  </label>
                  <label className="field">
                    <span>翻译引擎</span>
                    <select
                      value={profile.provider}
                      onChange={(event) => updateProfile(profile.id, { provider: event.target.value, api: event.target.value })}
                    >
                      {Object.entries(providerLabels).map(([value, label]) => (
                        <option key={value} value={value}>{label}</option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span>模型 ID</span>
                    <input
                      value={profile.model ?? ""}
                      onChange={(event) => updateProfile(profile.id, { model: event.target.value })}
                      placeholder={profile.provider === "local_ct2" ? "nllb-200-distilled-600m-ct2" : "deepseek-v4-flash"}
                    />
                  </label>
                  {needsApiKey(profile.provider) ? (
                    <label className="field">
                      <span>API Key</span>
                      <div className="path-row">
                        <input
                          type={keyVisible ? "text" : "password"}
                          value={profile.api_key ?? ""}
                          onChange={(event) => updateProfile(profile.id, { api_key: event.target.value })}
                          placeholder="sk-..."
                        />
                        <button className="icon-button" type="button" onClick={() => toggleKeyVisible(profile.id)} aria-label={keyVisible ? "隐藏密钥" : "显示密钥"}>
                          {keyVisible ? <EyeOff size={16} /> : <Eye size={16} />}
                        </button>
                      </div>
                    </label>
                  ) : null}
                  {needsBaseUrl(profile.provider) ? (
                    <label className="field">
                      <span>API 地址</span>
                      <input
                        value={profile.base_url ?? ""}
                        onChange={(event) => updateProfile(profile.id, { base_url: event.target.value })}
                        placeholder="https://api.deepseek.com"
                      />
                    </label>
                  ) : null}
                  {supportsThinking(profile.provider) ? (
                    <>
                      <label className="field">
                        <span>Thinking 模式</span>
                        <select
                          value={profile.thinking ?? ""}
                          onChange={(event) => updateProfile(profile.id, { thinking: event.target.value as LlmProfile["thinking"] })}
                        >
                          <option value="">不发送</option>
                          <option value="disabled">关闭</option>
                          <option value="enabled">开启</option>
                        </select>
                      </label>
                      <label className="field">
                        <span>Reasoning effort</span>
                        <select
                          value={profile.reasoning_effort ?? ""}
                          onChange={(event) => updateProfile(profile.id, { reasoning_effort: event.target.value as LlmProfile["reasoning_effort"] })}
                        >
                          <option value="">不发送</option>
                          <option value="high">high</option>
                          <option value="max">max</option>
                        </select>
                      </label>
                    </>
                  ) : null}
                  <label className="field">
                    <span>超时 (秒)</span>
                    <input
                      type="number"
                      min={5}
                      max={600}
                      value={profile.timeout ?? 60}
                      onChange={(event) => updateProfile(profile.id, { timeout: Number(event.target.value) || 60 })}
                    />
                  </label>
                  {needsSystemPrompt(profile.provider) ? (
                    <label className="field">
                      <span>系统提示词（留空使用默认）</span>
                      <textarea
                        rows={4}
                        value={profile.system_prompt ?? ""}
                        onChange={(event) => updateProfile(profile.id, { system_prompt: event.target.value })}
                        placeholder="留空将使用内置的字幕翻译专家提示词"
                      />
                    </label>
                  ) : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>

      <button className="primary-action" type="button" onClick={save} disabled={saving}>
        {saving ? <Loader2 size={18} className="spin" /> : <Save size={18} />}
        保存 LLM 配置
      </button>
    </section>
  );
}

function ModelPanel({ models }: { models: ModelStatus[] }) {
  return (
    <section className="panel model-panel">
      <div className="section-heading">
        <CheckCircle2 size={18} />
        <h2>模型状态</h2>
      </div>
      <div className="model-list">
        {modelFallback(models).map((model) => (
          <div className="model-row" key={model.key}>
            <span className={model.available ? "dot ok" : "dot warn"} />
            <div>
              <strong>{model.label}</strong>
              <span>{model.detail || model.path || (model.available ? "可用" : "不可用")}</span>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function App() {
  const { config, health, tasks, logs, models, loading, error, wsConnected, actions } = useBackend();
  const [draft, setDraft] = useState<DraftTask>({ inputPath: "", outputDir: "", mode: "video" });
  const [theme, setTheme] = useState<ThemeMode>(() => (localStorage.getItem("videosubtitle-theme") as ThemeMode | null) ?? "light");
  const recentLogCount = useMemo(() => logs.filter((log) => log.level !== "debug").length, [logs]);

  useEffect(() => {
    localStorage.setItem("videosubtitle-theme", theme);
  }, [theme]);

  return (
    <main className="app-shell" data-theme={theme}>
      <header className="topbar">
        <div>
          <span className="eyebrow">VideoSubtitle</span>
          <h1>字幕生成与翻译工作台</h1>
        </div>
        <div className="topbar-actions">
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

      {error ? <div className="banner">{error}</div> : null}

      <div className="workspace">
        <aside className="left-rail">
          <TaskCreator config={config} draft={draft} setDraft={setDraft} onCreate={actions.createTask} />
          <ModelPanel models={models} />
        </aside>
        <section className="center-rail">
          <TaskList tasks={tasks} onPause={actions.pauseTask} onResume={actions.resumeTask} onCancel={actions.cancelTask} onDelete={actions.deleteTask} />
          <LogPanel logs={logs} recentLogCount={recentLogCount} onClear={actions.clearLogs} />
        </section>
        <aside className="right-rail">
          <ConfigPanel config={config} setConfig={actions.setConfig} onSave={actions.saveConfig} />
        </aside>
      </div>
    </main>
  );
}
