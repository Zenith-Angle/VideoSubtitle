import { Check, Save } from "lucide-react";
import { useEffect, useState } from "react";
import type { AppConfig, ContentProfile } from "../api/types";
import { asrPresets, languages, resolveAsrPreset } from "../ui/taskHelpers";
import type { TranslationServiceActions } from "./TranslationServiceManager";

export function ConfigPanel({
  config: savedConfig,
  onSaveGlobal,
  onDirtyChange,
}: {
  config: AppConfig;
  contentProfile: ContentProfile;
  setContentProfile: (p: ContentProfile) => void;
  setConfig: (config: AppConfig) => void;
  onSaveGlobal: (config: AppConfig) => Promise<void>;
  serviceActions: TranslationServiceActions;
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const [config, setDraftConfig] = useState(savedConfig);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");
  const [glossaryText, setGlossaryText] = useState(() =>
    Object.entries(config.translation.glossary || {})
      .map(([a, b]) => `${a} = ${b}`)
      .join("\n"),
  );
  useEffect(() => {
    if (!dirty) {
      setDraftConfig(savedConfig);
      setGlossaryText(
        Object.entries(savedConfig.translation.glossary || {})
          .map(([a, b]) => `${a} = ${b}`)
          .join("\n"),
      );
    }
  }, [savedConfig, dirty]);
  useEffect(() => {
    onDirtyChange?.(dirty);
  }, [dirty, onDirtyChange]);
  useEffect(() => {
    if (!dirty) return;
    const guard = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", guard);
    return () => window.removeEventListener("beforeunload", guard);
  }, [dirty]);
  function update(next: AppConfig) {
    setDraftConfig(next);
    setDirty(true);
    setMessage("");
  }
  function translation(patch: Partial<AppConfig["translation"]>) {
    update({ ...config, translation: { ...config.translation, ...patch } });
  }
  async function save() {
    const glossary: Record<string, string> = Object.create(null);
    for (const line of glossaryText.split("\n").filter((l) => l.trim())) {
      const i = line.indexOf("=");
      if (i < 1 || !line.slice(i + 1).trim()) {
        setMessage("术语请按“原文 = 译文”填写，每行一项。");
        return;
      }
      const key = line.slice(0, i).trim();
      if (Object.prototype.hasOwnProperty.call(glossary, key)) {
        setMessage(`术语重复：${key}`);
        return;
      }
      glossary[key] = line.slice(i + 1).trim();
    }
    setSaving(true);
    setMessage("");
    try {
      const next = {
        ...config,
        translation: { ...config.translation, glossary },
      };
      await onSaveGlobal(next);
      setDirty(false);
      setMessage("偏好已保存，下一个任务开始生效。");
    } catch (e) {
      setMessage(e instanceof Error ? e.message : "保存失败，请重试。");
    } finally {
      setSaving(false);
    }
  }
  return (
    <section className="settings-page">
      <div className="settings-block">
        <div className="settings-description">
          <span className="overline">01 / LANGUAGE</span>
          <h2>语言与输出</h2>
          <p>设定新任务的默认语言和输出方式。</p>
        </div>
        <div className="form-grid">
          <label className="field">
            <span>是否翻译</span>
            <select
              disabled={saving}
              value={config.translation.enabled ? "on" : "off"}
              onChange={(e) =>
                translation({ enabled: e.target.value === "on" })
              }
            >
              <option value="on">生成翻译字幕</option>
              <option value="off">仅生成原文</option>
            </select>
          </label>
          <label className="field">
            <span>目标语言</span>
            <select
              disabled={saving}
              value={config.translation.target_language}
              onChange={(e) => translation({ target_language: e.target.value })}
            >
              {languages
                .filter((l) => l.value !== "auto")
                .map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.label}
                  </option>
                ))}
            </select>
          </label>
          <label className="field">
            <span>默认原文语言</span>
            <select
              disabled={saving}
              value={config.translation.source_language}
              onChange={(e) => {
                translation({ source_language: e.target.value });
              }}
            >
              {languages.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      <div className="settings-block">
        <div className="settings-description">
          <span className="overline">02 / QUALITY</span>
          <h2>翻译质量</h2>
          <p>
            给模型足够的上下文，并明确你对表达的要求。时间轴与字幕完整性始终受到保护。
          </p>
        </div>
        <div className="field-stack">
          <label className="field">
            <span>
              相邻上下文 <small>每侧字幕条数</small>
            </span>
            <select
              disabled={saving}
              value={config.translation.context_cues ?? 4}
              onChange={(e) =>
                translation({ context_cues: Number(e.target.value) })
              }
            >
              {[0, 2, 4, 6, 8, 12, 20].map((n) => (
                <option value={n} key={n}>
                  {n === 0 ? "不附加上下文" : `前后各 ${n} 条`}
                </option>
              ))}
            </select>
            <small>
              上下文仅用于消歧，不会重复输出；过长请求会自动缩小范围。
            </small>
          </label>
          <div className="form-grid">
            <label className="switch-field refine-switch">
              <span>
                自动多轮打磨
                <small>仅处理未通过审校的句子</small>
              </span>
              <input
                type="checkbox"
                disabled={saving}
                checked={config.translation.auto_refine_enabled ?? true}
                onChange={(e) =>
                  translation({ auto_refine_enabled: e.target.checked })
                }
              />
            </label>
            <label className="field">
              <span>
                最多追加轮数 <small>达到质量标准会提前停止</small>
              </span>
              <select
                disabled={saving || !(config.translation.auto_refine_enabled ?? true)}
                value={config.translation.auto_refine_max_rounds ?? 2}
                onChange={(e) =>
                  translation({ auto_refine_max_rounds: Number(e.target.value) })
                }
              >
                {[1, 2, 3, 4].map((n) => (
                  <option value={n} key={n}>{n} 轮</option>
                ))}
              </select>
            </label>
          </div>
          <label className="field">
            <span>翻译要求</span>
            <textarea
              disabled={saving}
              rows={4}
              maxLength={8000}
              value={config.translation.instructions || ""}
              onChange={(e) => translation({ instructions: e.target.value })}
              placeholder="例如：使用自然、简洁的口语，保留人物称呼与语气，不擅自补写对白。"
            />
          </label>
          <label className="field">
            <span>
              术语表 <small>原文 = 译文</small>
            </span>
            <textarea
              disabled={saving}
              rows={5}
              value={glossaryText}
              onChange={(e) => {
                setGlossaryText(e.target.value);
                setDirty(true);
                setMessage("");
              }}
              placeholder={
                "每行填写一个术语，例如：\n先生 = 老师\nProject Atlas = 阿特拉斯计划"
              }
            />
            <small>适合统一姓名、称呼和专有名词，最多 200 项。</small>
          </label>
        </div>
      </div>
      <div className="settings-block">
        <div className="settings-description">
          <span className="overline">03 / LOCAL ENGINE</span>
          <h2>本地识别</h2>
          <p>音视频只运行一次所选模型。已有 SRT 直接进入翻译与自动审校。</p>
        </div>
        <div className="form-grid">
          <label className="field">
            <span>默认识别模型</span>
            <select
              disabled={saving}
              value={resolveAsrPreset(config).value}
              onChange={(e) => {
                const p = asrPresets.find((p) => p.value === e.target.value)!;
                update({
                  ...config,
                  asr: {
                    ...config.asr,
                    preset: p.value,
                    engine: p.engine,
                    model: p.model,
                  },
                });
              }}
            >
              {asrPresets.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>计算设备</span>
            <select
              disabled={saving}
              value={config.asr.device}
              onChange={(e) =>
                update({
                  ...config,
                  asr: { ...config.asr, device: e.target.value },
                })
              }
            >
              <option value="auto">自动选择</option>
              <option value="cpu">CPU</option>
              <option value="cuda">NVIDIA GPU</option>
            </select>
          </label>
          <label className="field full">
            <span>模型目录</span>
            <input
              disabled={saving}
              value={config.paths.model_dir}
              onChange={(e) =>
                update({
                  ...config,
                  paths: { ...config.paths, model_dir: e.target.value },
                })
              }
            />
          </label>
        </div>
      </div>
      <div className="settings-save">
        <span role="status">
          {message || (dirty ? "有尚未保存的修改" : "你的默认处理偏好")}
        </span>
        <button
          className="primary-action"
          onClick={() => void save()}
          disabled={saving || !dirty}
        >
          {dirty ? <Save size={17} /> : <Check size={17} />}
          {saving ? "正在保存…" : "保存处理偏好"}
        </button>
      </div>
    </section>
  );
}
