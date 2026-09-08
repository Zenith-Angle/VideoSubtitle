import { Clapperboard, Loader2, Save, Settings2 } from "lucide-react";
import { useState } from "react";
import type { AppConfig, ContentProfile } from "../api/types";
import { asrPresets, languages, normalizeWorkflowMode, resolveAsrPreset } from "../ui/taskHelpers";
import { TranslationServiceManager, type TranslationServiceActions } from "./TranslationServiceManager";

export function ConfigPanel({ config, contentProfile, setContentProfile, setConfig, onSaveGlobal, serviceActions }: {
  config: AppConfig;
  contentProfile: ContentProfile;
  setContentProfile: (profile: ContentProfile) => void;
  setConfig: (config: AppConfig) => void;
  onSaveGlobal: (config: AppConfig) => Promise<void>;
  serviceActions: TranslationServiceActions;
}) {
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);

  function updateConfig(producer: (current: AppConfig) => AppConfig) {
    setConfig(producer(config));
    setDirty(true);
  }

  async function saveGlobal() {
    setSaving(true);
    try {
      await onSaveGlobal(config);
      setDirty(false);
    } catch {
      // The backend hook owns the visible error; keep the draft dirty for retry.
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel config-panel">
      <div className="section-heading"><Settings2 size={18} /><h2>配置</h2></div>
      <div className="workflow-setting">
        <span className="subheading">默认工作流</span>
        <div className="segmented workflow-segmented" aria-label="默认工作流">
          {(["basic", "advanced"] as const).map((workflowMode) => (
            <button
              key={workflowMode}
              className={normalizeWorkflowMode(config.workflow?.mode) === workflowMode ? "active" : ""}
              onClick={() => updateConfig((current) => ({ ...current, workflow: { ...current.workflow, mode: workflowMode } }))}
              type="button"
            >
              {workflowMode === "basic" ? "基础" : "进阶"}
            </button>
          ))}
        </div>
      </div>
      <div className="content-label-setting">
        <span className="subheading">内容标签</span>
        <div className="content-label-list" aria-label="内容标签">
          <button
            className={contentProfile === "jav" ? "active" : ""}
            type="button"
            aria-label="JAV 内容标签"
            aria-pressed={contentProfile === "jav"}
            onClick={() => setContentProfile(contentProfile === "jav" ? "general" : "jav")}
          >
            <Clapperboard size={13} aria-hidden="true" />
            JAV
          </button>
        </div>
      </div>
      <div className="config-grid">
        <label className="field"><span>是否翻译</span><select
          value={config.translation.enabled === false ? "off" : "on"}
          onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, enabled: event.target.value === "on" } }))}
        ><option value="on">开启纠正与翻译</option><option value="off">关闭，仅输出原文</option></select></label>
        <label className="field"><span>当前后端地址</span><input value={config.backend_url} readOnly aria-readonly="true" /></label>
        <label className="field"><span>模型目录</span><input value={config.paths.model_dir} onChange={(event) => updateConfig((current) => ({ ...current, paths: { ...current.paths, model_dir: event.target.value } }))} /></label>
        <label className="field">
          <span>默认 ASR Preset</span>
          <select value={resolveAsrPreset(config).value} onChange={(event) => {
            const preset = asrPresets.find((item) => item.value === event.target.value) ?? asrPresets[0];
            updateConfig((current) => ({ ...current, asr: { ...current.asr, preset: preset.value, asr_preset: preset.value, engine: preset.engine, model: preset.model } }));
          }}>
            {asrPresets.map((preset) => <option key={preset.value} value={preset.value}>{preset.label}</option>)}
          </select>
        </label>
        <label className="field"><span>默认识别语言</span><select value={config.translation.source_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, source_language: event.target.value } }))}>{languages.map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
        <label className="field"><span>目标语言</span><select value={config.translation.target_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, target_language: event.target.value } }))}>{languages.filter((language) => language.value !== "auto").map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
      </div>

      <button className="global-save-action" type="button" onClick={() => void saveGlobal()} disabled={saving || !dirty}>
        {saving ? <Loader2 size={16} className="spin" /> : <Save size={16} />}保存常规设置
      </button>

      <TranslationServiceManager config={config} actions={serviceActions} />
    </section>
  );
}
