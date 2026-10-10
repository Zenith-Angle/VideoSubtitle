import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { AgentCue, TaskRecord } from '../api/types';
import { useConfirmation } from './ConfirmationProvider';

export function AgentProgress({task, backendUrl, onDirtyChange}: {task: TaskRecord; backendUrl?: string; onDirtyChange?: (id: string, dirty: boolean) => void}) {
  const confirm = useConfirmation();
  const [entries, setEntries] = useState<AgentCue[]>([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [opened, setOpened] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [dirtyIds, setDirtyIds] = useState<number[]>([]);
  const savedTexts = useRef(new Map<number, string>());
  const cuesRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    onDirtyChange?.(task.id, dirtyIds.length > 0);
    return () => onDirtyChange?.(task.id, false);
  }, [task.id, dirtyIds, onDirtyChange]);
  useEffect(() => {
    if (!dirtyIds.length) return;
    const guard = (event: BeforeUnloadEvent) => {event.preventDefault(); event.returnValue = '';};
    window.addEventListener('beforeunload', guard);
    return () => window.removeEventListener('beforeunload', guard);
  }, [dirtyIds]);
  const agent = task.agent;
  if (!agent?.total) return null;
  async function load(nextOffset = 0) {
    if (dirtyIds.length && !await confirm({title: '字幕尚未保存', message: '翻页会放弃当前页未保存的字幕修改。', confirmLabel: '放弃并翻页', cancelLabel: '留在当前页'})) return;
    setBusy(true); setMessage('');
    try {
      const result = await api.agentCues(task.id, nextOffset, backendUrl);
      setEntries(result.entries); setTotal(result.total); setOffset(nextOffset); setOpened(true);
      savedTexts.current = new Map(result.entries.map(cue => [cue.source.id, cue.text]));
      setDirtyIds([]);
      requestAnimationFrame(() => {
        cuesRef.current?.scrollTo({top: 0, behavior: 'instant'});
        cuesRef.current?.focus({preventScroll: true});
      });
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  async function save(cue: AgentCue) {
    setBusy(true); setMessage('');
    try {
      await api.editAgentCue(task.id, cue.source.id, cue.text, backendUrl);
      savedTexts.current.set(cue.source.id, cue.text);
      setDirtyIds(current => current.filter(id => id !== cue.source.id));
      setMessage(`第 ${cue.source.id} 条译文已保存。`);
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  async function draft() {
    setBusy(true); setMessage('');
    try {
      const file = await api.downloadArtifact(task.id, 'draft', backendUrl);
      const url = URL.createObjectURL(file.blob);
      const a = document.createElement('a'); a.href = url; a.download = file.filename; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  const editable = agent.schema === 'direct-translation-v1' && ['completed', 'needs_attention'].includes(task.status);
  return <div className="agent-progress">
    <div className="agent-counts"><span>已翻译对白 <b>{agent.ready}/{agent.total}</b></span><span>待翻译 <b>{agent.pending}</b></span></div>
    {task.status === 'needs_attention' ? <p>已完成译文已保存。补全或修改译文后继续处理，或修复服务后继续。</p> : null}
    <div className="row-actions"><button className="button-secondary" disabled={busy} onClick={() => opened ? setOpened(false) : void load()}>{opened ? '收起字幕' : '查看原文与译文'}</button>
      {task.status !== 'completed' && agent.ready > 0 ? <button className="button-secondary" disabled={busy} onClick={() => void draft()}>下载已完成部分</button> : null}</div>
    {opened ? <div className="agent-cues" ref={cuesRef} tabIndex={-1} aria-label="当前页对白">{entries.map(cue => <div className="agent-cue" key={cue.source.id}>
      <p><b>第 {cue.source.id} 条 · {(cue.source.start_ms / 1000).toFixed(1)}–{(cue.source.end_ms / 1000).toFixed(1)} 秒</b>{cue.issue ? ` · ${cue.issue}` : ''}</p>
      <p className="agent-source">原文：{cue.source.text}</p>
      <label>译文<textarea aria-label={`第 ${cue.source.id} 条译文`} readOnly={!editable} value={cue.text} maxLength={10000} onChange={event => {
        const text = event.target.value;
        setEntries(current => current.map(item => item.source.id === cue.source.id ? {...item, text} : item));
        setDirtyIds(current => text === savedTexts.current.get(cue.source.id) ? current.filter(id => id !== cue.source.id) : [...new Set([...current, cue.source.id])]);
      }}/></label>
      {editable ? <button className="button-secondary" disabled={busy || !cue.text.trim() || !dirtyIds.includes(cue.source.id)} onClick={() => void save(cue)}>保存修改</button> : null}
    </div>)}<div className="row-actions"><button disabled={busy || offset === 0} onClick={() => void load(Math.max(0, offset - 30))}>上一页</button><span>{total ? offset + 1 : 0}–{Math.min(total, offset + entries.length)} / {total}</span><button disabled={busy || offset + entries.length >= total} onClick={() => void load(offset + 30)}>下一页</button></div></div> : null}
    <details className="agent-details"><summary>执行记录</summary><ol>{agent.events?.map((event, index) => <li key={index}>{event.message}</li>)}</ol></details>
    {message ? <p role="status">{message}</p> : null}
  </div>;
}
