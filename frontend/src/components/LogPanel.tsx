import { Loader2, TerminalSquare, Trash2 } from "lucide-react";
import { useState } from "react";
import type { LogEntry } from "../api/types";

export function LogPanel({ logs, recentLogCount, onClear }: { logs: LogEntry[]; recentLogCount: number; onClear: () => Promise<void> }) {
  const [clearing, setClearing] = useState(false);

  async function clearLogs() {
    setClearing(true);
    try { await onClear(); } finally { setClearing(false); }
  }

  return (
    <section className="panel log-panel">
      <div className="section-heading log-heading">
        <TerminalSquare size={18} /><h2>日志</h2><span>{recentLogCount}</span>
        <button className="log-clear-button" type="button" onClick={clearLogs} disabled={clearing || logs.length === 0}>
          {clearing ? <Loader2 size={14} className="spin" /> : <Trash2 size={14} />}清除
        </button>
      </div>
      <div className="log-stream">
        {logs.length === 0 ? <div className="empty-state">等待后端日志</div> : logs.map((log, index) => (
          <div className={`log-line ${log.level}`} key={`${log.time}-${index}`}>
            <span>{log.time ? new Date(log.time).toLocaleTimeString() : "--:--:--"}</span><strong>{log.level}</strong>
            <p>{log.logger ? <em>{log.logger}</em> : null}{log.task_id ? <em>{log.task_id.slice(0, 8)}</em> : null}{log.message}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
