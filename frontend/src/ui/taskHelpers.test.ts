import { describe, expect, it } from "vitest";

import { defaultConfig, mergeConfig } from "../api/client";
import { buildTaskPayload, resolveTaskSettings, stageLabel, taskProgressCaption, taskStageDetail, workflowModeLabel, type DraftTask } from "./taskHelpers";

const draft: DraftTask = {
  inputPath: "C:\\media\\episode.mp4",
  outputDir: "",
  mode: "video",
};

describe("task workflow settings", () => {
  it("falls back to basic when a legacy config has no workflow block", () => {
    const config = mergeConfig({ workflow: undefined });
    expect(config.workflow.mode).toBe("basic");
  });

  it("merges an explicit advanced default without losing nested defaults", () => {
    const config = mergeConfig({ workflow: { mode: "advanced" }, asr: { language: "ja" } });
    expect(config.workflow.mode).toBe("advanced");
    expect(config.asr.language).toBe("ja");
    expect(config.asr.engine).toBe(defaultConfig.asr.engine);
  });

  it("prefers task overrides over config defaults", () => {
    const settings = resolveTaskSettings({
      ...defaultConfig,
      workflow: { mode: "basic" },
      asr: { ...defaultConfig.asr, preset: "sensevoice-optimized" },
      translation: { ...defaultConfig.translation, source_language: "auto" },
    }, { ...draft, workflowMode: "advanced", asrPreset: "large-v3-turbo", sourceLanguage: "ja" });

    expect(settings.workflowMode).toBe("advanced");
    expect(settings.asrPreset.value).toBe("large-v3-turbo");
    expect(settings.sourceLanguage).toBe("ja");
  });

  it("always resolves workflow, ASR preset, and language into the request", () => {
    const payload = buildTaskPayload({
      ...defaultConfig,
      workflow: { mode: "advanced" },
      translation: { ...defaultConfig.translation, source_language: "auto" },
    }, { ...draft, asrPreset: "whisperx-silero-optimized", sourceLanguage: "ja" }, true);

    expect(payload.workflow_mode).toBe("advanced");
    expect(payload.asr_preset).toBe("whisperx-silero-optimized");
    expect(payload.source_language).toBe("ja");
    expect(payload.input_path).toBe(draft.inputPath);
    expect(payload.content_profile).toBe("general");
  });

  it("sends JAV content profile when selected", () => {
    const payload = buildTaskPayload(defaultConfig, { ...draft, contentProfile: "jav" }, true);

    expect(payload.content_profile).toBe("jav");
  });

  it("forces subtitle input to basic because advanced requires three ASR tracks", () => {
    const payload = buildTaskPayload(
      defaultConfig,
      { ...draft, mode: "subtitle", workflowMode: "advanced" },
      true,
    );

    expect(payload.workflow_mode).toBe("basic");
  });

  it("renders the whole-film correction stage and advanced workflow precisely", () => {
    const task = {
      id: "task",
      status: "running",
      stage: "asr_reconciling",
      stage_progress: 50,
    };

    expect(workflowModeLabel("advanced")).toBe("进阶两阶段");
    expect(stageLabel("asr_reconciling")).toBe("整片 AI 校正");
    expect(taskStageDetail(task, 50, 43)).toBe("50% · 整片 AI 校正");
    expect(taskProgressCaption(task, 43)).toBe("整片 AI 校正 50%");
  });
});
