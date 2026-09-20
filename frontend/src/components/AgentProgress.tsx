import { useState } from 'react';
import { api } from '../api/client';
import type { AgentCue, TaskRecord } from '../api/types';

export function AgentProgress({task, backendUrl}: {task: TaskRecord; backendUrl?: string}) {
  const [entries, setEntries] = useState<AgentCue[]>([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [opened, setOpened] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const agent = task.agent;
  if (!agent?.total) return null;
  const semantic = agent.schema?.startsWith('semantic-');
  const canReview = task.status === 'needs_attention' || (task.status === 'completed' && !!agent.warning_count);
  async function download(kind: 'draft' | 'review') {
    setBusy(true); setMessage('');
    try {
      const file = await api.downloadArtifact(task.id, kind, backendUrl);
      const url = URL.createObjectURL(file.blob);
      const a = document.createElement('a'); a.href = url; a.download = file.filename; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  async function load(nextOffset = 0) {
    setBusy(true); setMessage('');
    try {
      const result = await api.agentCues(task.id, nextOffset, backendUrl);
      setEntries(result.entries); setTotal(result.total); setOffset(nextOffset); setOpened(true);
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  async function save(cue: AgentCue) {
    setBusy(true); setMessage('');
    try {
      await api.editAgentCue(task.id, cue.source.id, cue.text, backendUrl);
      setMessage(`第 ${cue.source.id} 条已保存。点击“继续处理”重新生成输出，已完成译文会复用。`);
    } catch (error) { setMessage(String(error)); }
    finally { setBusy(false); }
  }
  return <div className="agent-progress">
    <ol className="agent-steps" aria-label="字幕执行流程">
      {(semantic ? ['识别原文', '全片上下文与话语翻译', '独立审校与自动打磨', '生成字幕'] : ['识别原文', '上下文翻译', '局部修复与审校', '输出字幕']).map((label, index) =>
        <li key={label} className={index === 0 || (index === 1 && agent.pending === 0) || (index === 2 && (semantic ? agent.action === 'finished' : agent.ready === agent.total)) || (index === 3 && task.status === 'completed') ? 'complete' : ''}>{label}</li>)}
    </ol>
    <div className="agent-counts"><span>{semantic ? '已处理话语' : '已完成'} <b>{agent.ready}/{agent.total}</b></span>{semantic && agent.accepted_count != null ? <span>质量已通过 <b>{agent.accepted_count}</b></span> : null}{semantic && !!agent.polished_count ? <span>自动打磨 <b>{agent.polished_count}</b></span> : null}{semantic && !!agent.source_uncertain_count ? <span>原文存疑 <b>{agent.source_uncertain_count}</b></span> : null}<span>待核对 <b>{agent.draft}</b></span><span>待翻译 <b>{agent.pending}</b></span>{!!agent.warning_count && <span>核对提示 <b>{agent.warning_count}</b></span>}</div>
    <details className="agent-details"><summary>查看执行过程</summary><ol>{agent.events?.map((event, index) => <li key={index}>{event.message}</li>)}</ol></details>
    {canReview ? <div className="agent-intervention">
      <p>{task.status === 'completed' ? '完整字幕已可用。以下听写或译法仍有疑点，可按需核对并修正。' : '已完成结果会继续复用。可以继续处理或先修正问题话语；服务异常时可在“翻译服务”中修复配置。'}</p>
      {semantic && <button className="button-secondary" disabled={busy} onClick={() => void download(task.status === 'completed' ? 'review' : 'draft')}>{task.status === 'completed' ? '下载核对报告' : '下载已完成部分（草稿）'}</button>}
      <button className="button-secondary" disabled={busy} onClick={() => opened ? setOpened(false) : void load()}>{opened ? '收起问题字幕' : '查看与修正问题字幕'}</button>
      {opened ? <div className="agent-cues">{entries.map(cue => <div className="agent-cue" key={cue.source.id}>
        <p><b>第 {cue.source.id} 条 · {(cue.source.start_ms / 1000).toFixed(1)} 秒</b> · {cue.issue || '等待处理'}</p>
        <p className="agent-source">原文：{cue.source.text}</p>
        <label>译文<textarea value={cue.text} maxLength={10000} onChange={event => setEntries(current => current.map(item => item.source.id === cue.source.id ? {...item, text: event.target.value} : item))}/></label>
        <button className="button-secondary" disabled={busy || !cue.text.trim()} onClick={() => void save(cue)}>保存修正</button>
      </div>)}<div className="row-actions"><button disabled={busy || offset === 0} onClick={() => void load(Math.max(0, offset - 30))}>上一页</button><span>{total ? offset + 1 : 0}–{Math.min(total, offset + entries.length)} / {total}</span><button disabled={busy || offset + entries.length >= total} onClick={() => void load(offset + 30)}>下一页</button></div></div> : null}
      {message ? <p role="status">{message}</p> : null}
    </div> : null}
  </div>;
}
