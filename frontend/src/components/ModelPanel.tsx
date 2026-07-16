import { CheckCircle2 } from "lucide-react";
import type { ModelStatus } from "../api/types";
import { modelFallback } from "../ui/taskHelpers";

export function ModelPanel({ models }: { models: ModelStatus[] }) {
  return (
    <section className="panel model-panel">
      <div className="section-heading"><CheckCircle2 size={18} /><h2>模型状态</h2></div>
      <div className="model-list">
        {modelFallback(models).map((model) => (
          <div className="model-row" key={model.key}>
            <span className={model.available ? "dot ok" : "dot warn"} />
            <div><strong>{model.label}</strong><span>{model.detail || model.path || (model.available ? "可用" : "不可用")}</span></div>
          </div>
        ))}
      </div>
    </section>
  );
}
