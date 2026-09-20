import { open } from "@tauri-apps/plugin-dialog";
import type { AppConfig, ContentProfile, ModelStatus, SubtitleTaskRequest, TaskRecord, WorkflowMode } from "../api/types";

export type TaskMode = "video" | "audio" | "subtitle" | "batch";
type ThemeMode = "light" | "dark";

export interface DraftTask {
  inputPath: string;
  outputDir: string;
  mode: TaskMode;
  workflowMode?: WorkflowMode;
  contentProfile?: ContentProfile;
  asrPreset?: string;
  sourceLanguage?: string;
}

export const asrPresets = [
  { value: "large-v3", label: "Whisper · Large V3", engine: "faster-whisper", model: "large-v3" },
  { value: "large-v3-turbo", label: "Whisper · Large V3 Turbo", engine: "faster-whisper", model: "large-v3-turbo" },
  { value: "sensevoice-optimized", label: "SenseVoice · 优化版", engine: "sensevoice", model: "sensevoice" },
  { value: "whisperx-silero-optimized", label: "WhisperX · Silero 优化版", engine: "whisperx", model: "large-v3-turbo" },
];
const visibleModelKeys = new Set([
  "large-v3",
  "large-v3-turbo",
  "sensevoice-optimized",
  "whisperx-silero-optimized",
  "nllb-200-distilled-600m-ct2",
  "opus-mt-ja-zh-ct2",
]);
const videoExtensions = new Set([".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"]);
const audioExtensions = new Set([".mp3", ".wav", ".m4a", ".m4s", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"]);
const subtitleExtensions = new Set([".srt"]);
export const languages = [
  { value: "auto", label: "自动" },
  { value: "en", label: "英语" },
  { value: "ja", label: "日语" },
  { value: "zh", label: "中文" },
  { value: "ko", label: "韩语" },
];

export function statusLabel(status?: string) {
  const map: Record<string, string> = {
    queued: "排队中",
    running: "运行中",
    paused: "已暂停",
    needs_attention: "进度已保存",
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

export function inferTaskMode(path: string, fallback: TaskMode = "batch"): TaskMode {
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

export function hasKnownFileExtension(path: string) {
  const extension = extensionOf(path);
  return videoExtensions.has(extension) || audioExtensions.has(extension) || subtitleExtensions.has(extension);
}

export function modelFallback(models: ModelStatus[]) {
  const visibleModels = models.filter((model) => visibleModelKeys.has(model.key));
  if (visibleModels.length) {
    return visibleModels;
  }

  return [
    { key: "large-v3", label: "Whisper Large V3", available: false, detail: "等待后端返回状态" },
    { key: "large-v3-turbo", label: "large-v3-turbo", available: false, detail: "等待后端返回状态" },
    { key: "sensevoice-optimized", label: "SenseVoice 优化版", available: false, detail: "等待后端返回状态" },
    { key: "whisperx-silero-optimized", label: "WhisperX Silero 优化版", available: false, detail: "等待后端返回状态" },
    { key: "nllb-200-distilled-600m-ct2", label: "NLLB 200 CT2", available: false, detail: "等待后端返回状态" },
    { key: "opus-mt-ja-zh-ct2", label: "OPUS MT JA-ZH CT2", available: false, detail: "等待后端返回状态" },
  ];
}

export function resolveAsrPreset(config: AppConfig) {
  const preset = config.asr.preset || config.asr.asr_preset || config.asr.model || "large-v3";
  return asrPresets.find((item) => item.value === preset) ?? asrPresets[0];
}

export function normalizeWorkflowMode(value?: string): WorkflowMode {
  return "single_track";
}

export function workflowModeLabel(value?: string): string {
  return "单音轨翻译";
}

export function resolveWorkflowMode(config: AppConfig, draft?: Pick<DraftTask, "workflowMode">): WorkflowMode {
  const override = draft?.workflowMode === "advanced" || draft?.workflowMode === "basic" ? draft.workflowMode : undefined;
  return normalizeWorkflowMode(override ?? config.workflow?.mode);
}

export interface ResolvedTaskSettings {
  workflowMode: WorkflowMode;
  asrPreset: (typeof asrPresets)[number];
  sourceLanguage: string;
  asrRecommendation?: string;
}

export function resolveTaskSettings(config: AppConfig, draft: DraftTask): ResolvedTaskSettings {
  const configuredPreset = resolveAsrPreset(config);
  const sourceLanguage = draft.sourceLanguage?.trim() || config.translation.source_language || config.asr.language || "auto";
  const explicitPreset = draft.asrPreset?.trim();
  const qualityFirstJav = draft.contentProfile === "jav"
    && (sourceLanguage === "ja" || sourceLanguage === "auto")
    && !explicitPreset
    && configuredPreset.value === "sensevoice-optimized";
  const requestedPreset = qualityFirstJav ? "large-v3" : (explicitPreset || configuredPreset.value);
  const asrPreset = asrPresets.find((item) => item.value === requestedPreset) ?? configuredPreset;
  return {
    workflowMode: resolveWorkflowMode(config, draft),
    asrPreset,
    sourceLanguage,
    asrRecommendation: qualityFirstJav ? "JAV 日语优先使用 Whisper Large V3" : undefined,
  };
}

export function buildTaskPayload(config: AppConfig, draft: DraftTask): SubtitleTaskRequest {
  const settings = resolveTaskSettings(config, draft);
  const contentProfile: ContentProfile = draft.contentProfile === "jav" ? "jav" : "general";
  return {
    input_path: draft.inputPath.trim(),
    output_dir: draft.outputDir.trim() || undefined,
    kind: draft.mode,
    workflow_mode: settings.workflowMode,
    content_profile: contentProfile,
    source_language: settings.sourceLanguage,
    target_language: config.translation.target_language,
    asr_preset: settings.asrPreset.value,
    asr_engine: settings.asrPreset.engine,
    asr_model: settings.asrPreset.model,
    translation_profile: config.translation.primary_profile,
    fallback_chain: config.translation.fallback_chain,
  };
}

export async function pickPath(directory: boolean): Promise<string | undefined> {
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

export function clampProgress(value?: number) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, value));
}

export function formatSeconds(value?: number | null) {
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

export function stageLabel(stage?: string) {
  const map: Record<string, string> = {
    pending: "准备中",
    extracting_audio: "提取音频",
    transcribing: "字幕识别",
    asr_reconciling: "原文 AI 纠正",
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

export function taskStageDetail(task: TaskRecord, stageProgress: number, overallProgress: number) {
  if (task.stage === "translating" && task.total_segments) {
    return `${task.translated_count ?? 0}/${task.total_segments} 条`;
  }
  if (task.stage === "transcribing") {
    if (task.duration_seconds) {
      return `${stageProgress}% · ${formatSeconds(task.processed_seconds)}/${formatSeconds(task.duration_seconds)}`;
    }
    return `${stageProgress}% · 等待时间轴`;
  }
  if (task.stage === "asr_reconciling") {
    return `${stageProgress}% · 原文 AI 纠正`;
  }
  if (task.stage === "batch" && task.message) {
    return task.message;
  }
  return `${stageProgress}% 当前阶段 · ${overallProgress}% 总进度`;
}

export function taskProgressCaption(task: TaskRecord, overallProgress: number) {
  if (task.stage === "transcribing" && task.duration_seconds) {
    return `对白识别已处理 ${formatSeconds(task.processed_seconds)} / ${formatSeconds(task.duration_seconds)}`;
  }
  if (task.stage === "translating" && task.total_segments) {
    return `翻译 ${task.translated_count ?? 0} / ${task.total_segments} 条`;
  }
  if (task.stage === "asr_reconciling") {
    return `原文 AI 纠正 ${task.stage_progress ?? overallProgress}%`;
  }
  return `总进度 ${overallProgress}%`;
}
