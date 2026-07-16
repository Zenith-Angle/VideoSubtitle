import { ChevronDown, ChevronUp, Eye, EyeOff, Loader2, Plus, Save, Settings2, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { AppConfig, LlmProfile } from "../api/types";
import { asrPresets, languages, resolveAsrPreset } from "../ui/taskHelpers";

const providerLabels: Record<string, string> = {
  local_ct2: "本地 CT2",
  openai_compatible: "OpenAI ChatCompletions",
  "openai-completions": "OpenAI ChatCompletions",
};

function isRemoteProvider(provider: string) {
  return provider === "openai_compatible" || provider === "openai-completions";
}

export function ConfigPanel({ config, setConfig, onSave }: {
  config: AppConfig;
  setConfig: (config: AppConfig) => void;
  onSave: (config: AppConfig) => Promise<void>;
}) {
  const [saving, setSaving] = useState(false);
  const [profileDrafts, setProfileDrafts] = useState<LlmProfile[]>(config.llm_profiles);
  const [profileDraftDirty, setProfileDraftDirty] = useState(false);
  const [expandedProfiles, setExpandedProfiles] = useState<Set<string>>(new Set());
  const [visibleKeys, setVisibleKeys] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (!profileDraftDirty) setProfileDrafts(config.llm_profiles);
  }, [config.llm_profiles, profileDraftDirty]);

  const committedProfileIds = useMemo(() => new Set(config.llm_profiles.map((profile) => profile.id)), [config.llm_profiles]);
  const unusedFallbacks = config.llm_profiles.filter(
    (profile) => profile.id !== config.translation.primary_profile && !config.translation.fallback_chain.includes(profile.id),
  );
  const subtitlePlanning = config.translation.subtitle_planning ?? {
    enabled: false,
    preprocess_enabled: false,
    postprocess_enabled: false,
    predictive_completion: false,
  };

  function updateConfig(producer: (current: AppConfig) => AppConfig) {
    setConfig(producer(config));
  }

  function updateProfile(id: string, patch: Partial<LlmProfile>) {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => current.map((profile) => profile.id === id ? { ...profile, ...patch } : profile));
  }

  function toggleSet(setter: React.Dispatch<React.SetStateAction<Set<string>>>, id: string) {
    setter((current) => {
      const next = new Set(current);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  function moveFallback(index: number, direction: -1 | 1) {
    const target = index + direction;
    if (target < 0 || target >= config.translation.fallback_chain.length) return;
    const chain = [...config.translation.fallback_chain];
    [chain[index], chain[target]] = [chain[target], chain[index]];
    updateConfig((current) => ({ ...current, translation: { ...current.translation, fallback_chain: chain } }));
  }

  function addFallback(id: string) {
    if (!id || id === config.translation.primary_profile || config.translation.fallback_chain.includes(id)) return;
    updateConfig((current) => ({
      ...current,
      translation: { ...current.translation, fallback_chain: [...current.translation.fallback_chain, id] },
    }));
  }

  function addProfile() {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => [...current, {
      id: `profile-${Date.now()}`,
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
    }]);
  }

  async function save() {
    const profileIds = new Set(profileDrafts.map((profile) => profile.id));
    const nextConfig = {
      ...config,
      llm_profiles: profileDrafts,
      translation: {
        ...config.translation,
        primary_profile: profileIds.has(config.translation.primary_profile) ? config.translation.primary_profile : "",
        fallback_chain: config.translation.fallback_chain.filter((id) => profileIds.has(id)),
      },
    };
    setSaving(true);
    try {
      await onSave(nextConfig);
      setProfileDraftDirty(false);
      setProfileDrafts(nextConfig.llm_profiles);
    } catch {
      // useBackend owns the visible error banner; keep drafts dirty so retry is lossless.
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel config-panel">
      <div className="section-heading"><Settings2 size={18} /><h2>配置</h2></div>
      <div className="config-grid">
        <label className="field"><span>当前后端地址</span><input value={config.backend_url} readOnly aria-readonly="true" /></label>
        <label className="field"><span>模型目录</span><input value={config.paths.model_dir} onChange={(event) => updateConfig((current) => ({ ...current, paths: { ...current.paths, model_dir: event.target.value } }))} /></label>
        <label className="field">
          <span>ASR Preset</span>
          <select value={resolveAsrPreset(config).value} onChange={(event) => {
            const preset = asrPresets.find((item) => item.value === event.target.value) ?? asrPresets[0];
            updateConfig((current) => ({ ...current, asr: { ...current.asr, preset: preset.value, asr_preset: preset.value, engine: preset.engine, model: preset.model } }));
          }}>
            {asrPresets.map((preset) => <option key={preset.value} value={preset.value}>{preset.label}</option>)}
          </select>
        </label>
        <label className="field"><span>源语言</span><select value={config.translation.source_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, source_language: event.target.value } }))}>{languages.map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
        <label className="field"><span>目标语言</span><select value={config.translation.target_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, target_language: event.target.value } }))}>{languages.filter((language) => language.value !== "auto").map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
        <label className="field switch-field"><span>是否翻译</span><input type="checkbox" checked={config.translation.enabled} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, enabled: event.target.checked } }))} /></label>
        <label className="field switch-field"><span>LLM 字幕整理</span><input type="checkbox" checked={subtitlePlanning.enabled} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, subtitle_planning: { ...(current.translation.subtitle_planning ?? subtitlePlanning), enabled: event.target.checked } } }))} /></label>
        <label className="field switch-field"><span>翻译前规划</span><input type="checkbox" checked={subtitlePlanning.preprocess_enabled} disabled={!subtitlePlanning.enabled} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, subtitle_planning: { ...(current.translation.subtitle_planning ?? subtitlePlanning), preprocess_enabled: event.target.checked } } }))} /></label>
        <label className="field switch-field"><span>翻译后整理</span><input type="checkbox" checked={subtitlePlanning.postprocess_enabled} disabled={!subtitlePlanning.enabled} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, subtitle_planning: { ...(current.translation.subtitle_planning ?? subtitlePlanning), postprocess_enabled: event.target.checked } } }))} /></label>
        <label className="field switch-field"><span>预测补全残句</span><input type="checkbox" checked={subtitlePlanning.predictive_completion} disabled={!subtitlePlanning.enabled} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, subtitle_planning: { ...(current.translation.subtitle_planning ?? subtitlePlanning), predictive_completion: event.target.checked } } }))} /></label>
      </div>

      <div className="fallback-editor">
        <div className="subheading">翻译回退链</div>
        <label className="field"><span>主翻译</span><select value={config.translation.primary_profile} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, primary_profile: event.target.value, fallback_chain: current.translation.fallback_chain.filter((id) => id !== event.target.value) } }))}>{config.llm_profiles.map((profile) => <option key={profile.id} value={profile.id}>{profile.name}</option>)}</select></label>
        <div className="fallback-list">
          {config.translation.fallback_chain.map((id, index) => {
            const profile = config.llm_profiles.find((item) => item.id === id);
            return (
              <div className="fallback-row" key={id}>
                <span>{index + 1}</span><strong>{profile?.name ?? id}</strong>
                <button className="icon-button" type="button" onClick={() => moveFallback(index, -1)} disabled={index === 0} aria-label="上移"><ChevronUp size={16} /></button>
                <button className="icon-button" type="button" onClick={() => moveFallback(index, 1)} disabled={index === config.translation.fallback_chain.length - 1} aria-label="下移"><ChevronDown size={16} /></button>
                <button type="button" onClick={() => updateConfig((current) => ({ ...current, translation: { ...current.translation, fallback_chain: current.translation.fallback_chain.filter((item) => item !== id) } }))}>移除</button>
              </div>
            );
          })}
        </div>
        <select value="" onChange={(event) => addFallback(event.target.value)}><option value="">添加 fallback</option>{unusedFallbacks.map((profile) => <option key={profile.id} value={profile.id}>{profile.name}</option>)}</select>
      </div>

      <div className="profile-list">
        <div className="list-header"><div className="subheading">LLM 翻译 Profile</div><button className="add-profile-btn" type="button" onClick={addProfile}><Plus size={16} />新增</button></div>
        {profileDrafts.map((profile) => {
          const expanded = expandedProfiles.has(profile.id);
          const keyVisible = visibleKeys.has(profile.id);
          return (
            <div className="profile-card" key={profile.id}>
              <div className="profile-card-header" onClick={() => toggleSet(setExpandedProfiles, profile.id)}>
                <div className="profile-card-summary"><span className="provider-badge">{providerLabels[profile.provider] ?? profile.provider}</span><strong>{profile.name}</strong><span className="profile-model-hint">{profile.model || "未设置模型"}</span>{!committedProfileIds.has(profile.id) ? <span className="profile-model-hint">未保存</span> : null}</div>
                <div className="profile-card-actions">
                  <label className="toggle" onClick={(event) => event.stopPropagation()}><input type="checkbox" checked={profile.enabled} onChange={(event) => updateProfile(profile.id, { enabled: event.target.checked })} />{profile.enabled ? "已启用" : "停用"}</label>
                  <button className="icon-button" type="button" onClick={(event) => { event.stopPropagation(); setProfileDraftDirty(true); setProfileDrafts((current) => current.filter((item) => item.id !== profile.id)); }} aria-label="删除 Profile"><Trash2 size={14} /></button>
                  {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </div>
              </div>
              {expanded ? (
                <div className="profile-card-body">
                  <label className="field"><span>名称</span><input value={profile.name} onChange={(event) => updateProfile(profile.id, { name: event.target.value })} /></label>
                  <label className="field"><span>翻译引擎</span><select value={profile.provider} onChange={(event) => updateProfile(profile.id, { provider: event.target.value, api: event.target.value })}>{Object.entries(providerLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
                  <label className="field"><span>模型 ID</span><input value={profile.model ?? ""} onChange={(event) => updateProfile(profile.id, { model: event.target.value })} placeholder={profile.provider === "local_ct2" ? "nllb-200-distilled-600m-ct2" : "deepseek-v4-flash"} /></label>
                  {isRemoteProvider(profile.provider) ? <>
                    <label className="field"><span>API Key</span><div className="path-row"><input type={keyVisible ? "text" : "password"} value={profile.api_key ?? ""} onChange={(event) => updateProfile(profile.id, { api_key: event.target.value })} placeholder="sk-..." /><button className="icon-button" type="button" onClick={() => toggleSet(setVisibleKeys, profile.id)} aria-label={keyVisible ? "隐藏密钥" : "显示密钥"}>{keyVisible ? <EyeOff size={16} /> : <Eye size={16} />}</button></div></label>
                    <label className="field"><span>API 地址</span><input value={profile.base_url ?? ""} onChange={(event) => updateProfile(profile.id, { base_url: event.target.value })} placeholder="https://api.deepseek.com" /></label>
                    <label className="field"><span>Thinking 模式</span><select value={profile.thinking ?? ""} onChange={(event) => updateProfile(profile.id, { thinking: event.target.value as LlmProfile["thinking"] })}><option value="">不发送</option><option value="disabled">关闭</option><option value="enabled">开启</option></select></label>
                    <label className="field"><span>Reasoning effort</span><select value={profile.reasoning_effort ?? ""} onChange={(event) => updateProfile(profile.id, { reasoning_effort: event.target.value as LlmProfile["reasoning_effort"] })}><option value="">不发送</option><option value="high">high</option><option value="max">max</option></select></label>
                  </> : null}
                  <label className="field"><span>超时 (秒)</span><input type="number" min={5} max={600} value={profile.timeout ?? 60} onChange={(event) => updateProfile(profile.id, { timeout: Number(event.target.value) || 60 })} /></label>
                  {isRemoteProvider(profile.provider) ? <label className="field"><span>系统提示词（留空使用默认）</span><textarea rows={4} value={profile.system_prompt ?? ""} onChange={(event) => updateProfile(profile.id, { system_prompt: event.target.value })} placeholder="留空将使用内置的字幕翻译专家提示词" /></label> : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
      <button className="primary-action" type="button" onClick={save} disabled={saving}>{saving ? <Loader2 size={18} className="spin" /> : <Save size={18} />}保存配置</button>
    </section>
  );
}
