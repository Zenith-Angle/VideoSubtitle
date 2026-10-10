import { Download, FileAudio, Pause, Play } from 'lucide-react';
import { useState } from 'react';
import { api } from '../api/client';
import type { AppConfig, TaskRecord, SubtitleTaskRequest } from '../api/types';
import type { DraftTask } from '../ui/taskHelpers';
import { stageLabel, statusLabel } from '../ui/taskHelpers';
import { AgentProgress } from './AgentProgress';
import { TaskCreator } from './TaskCreator';
import { TaskList } from './TaskList';

type Actions = {createTask: (p: SubtitleTaskRequest) => Promise<void>; pauseTask: (id: string) => Promise<void>; resumeTask: (id: string) => Promise<void>; cancelTask: (id: string) => Promise<void>; deleteTask: (id: string) => Promise<void>; downloadArtifact: (id: string, kind: 'original' | 'translated' | 'streaming') => Promise<void>};

export function TranslationWorkspace({config, draft, setDraft, task, backendUrl, actions, onDirtyChange, children = [], onOpenChild}: {
  config: AppConfig; draft: DraftTask; setDraft: (d: DraftTask) => void; task?: TaskRecord; backendUrl?: string; actions: Actions;
  onDirtyChange?: (id: string, dirty: boolean) => void;
  children?: TaskRecord[]; onOpenChild?: (task: TaskRecord) => void;
}) {
  const [message, setMessage] = useState('');
  const [downloading, setDownloading] = useState(false);
  const [pending, setPending] = useState(false);
  async function act(action: () => Promise<void>) {
    setPending(true); setMessage('');
    try { await action(); }
    catch (error) { setMessage(error instanceof Error ? error.message : String(error)); }
    finally { setPending(false); }
  }
  async function download(kind: 'original' | 'translated') {
    if (!task) return;
    setDownloading(true); setMessage('');
    try {
      const file = await api.downloadArtifact(task.id, kind, backendUrl);
      const url = URL.createObjectURL(file.blob);
      const a = document.createElement('a'); a.href = url; a.download = file.filename; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {setMessage(String(error));}
    finally {setDownloading(false);}
  }
  if (!task) return <div className="workspace-intro"><div className="workspace-hero"><div>
    <h2>生成原文字幕，直接翻译。</h2><p>选择视频、音频或 SRT。识别证据、翻译进度和最终字幕保存在本机。</p>
  </div></div><TaskCreator config={config} draft={draft} setDraft={setDraft} onCreate={actions.createTask}/></div>;
  const progress = Math.max(0, Math.min(100, task.overall_progress ?? task.progress ?? 0));
  const sourceName = task.name || task.input_path?.split(/[\\/]/).pop() || task.id;
  const completed = task.status === 'completed';
  if (task.input_type === 'batch') return <section className="translation-workspace" aria-label="批量任务工作区">
    <div className="workspace-filebar"><div className="workspace-file-title"><div><strong>{sourceName}</strong><small>{task.input_path}</small></div></div><span className={`status ${task.status}`}>{statusLabel(task.status)}</span></div>
    <div className="subtitle-canvas"><h2>文件处理进度</h2><p>{task.translated_count || 0} / {task.total_segments || 0} 个文件已完成</p><p>{task.error || task.stage_detail}</p>
      <div className="row-actions">
        {task.status === 'running' ? <button disabled={pending} onClick={() => void act(() => actions.pauseTask(task.id))}>暂停批量任务</button> : null}
        {task.status === 'paused' ? <button disabled={pending} onClick={() => void act(() => actions.resumeTask(task.id))}>继续批量任务</button> : null}
        {['running', 'paused', 'queued'].includes(task.status) ? <button disabled={pending} onClick={() => void act(() => actions.cancelTask(task.id))}>取消批量任务</button> : null}
      </div>{message ? <p role="alert">{message}</p> : null}
      <p>每个文件独立保存字幕与处理进度，可打开文件工作区查看、继续处理或下载。</p>
    </div>
    <TaskList tasks={children} backendUrl={backendUrl} onPause={actions.pauseTask} onResume={actions.resumeTask} onCancel={actions.cancelTask} onDelete={actions.deleteTask} onDownload={actions.downloadArtifact} onOpen={onOpenChild} onDirtyChange={onDirtyChange}/>
  </section>;
  const asrDone = !['pending', 'extracting_audio', 'transcribing'].includes(task.stage || 'pending');
  const route = [{label:'识别原文',done:asrDone}, {label:'直接翻译',done:task.agent?.ready === task.agent?.total && !!task.agent?.total}, {label:'排版输出',done:completed}];
  return <section className="translation-workspace" aria-label="翻译工作区">
    <div className="workspace-filebar"><div className="workspace-file-title"><span className="file-mark"><FileAudio size={18}/></span>
      <div><strong>{sourceName}</strong><small>{task.input_path}</small></div></div>
      <div className="workspace-file-actions"><span className={`status ${task.status}`}>{statusLabel(task.status)}</span>
        {task.status === 'running' ? <button disabled={pending} onClick={() => void act(() => actions.pauseTask(task.id))}><Pause size={15}/>{pending ? '正在暂停…' : '暂停'}</button> : null}
        {['paused','failed','needs_attention','cancelled'].includes(task.status) ? <button disabled={pending} onClick={() => void act(() => actions.resumeTask(task.id))}><Play size={15}/>{pending ? '正在继续…' : '继续处理'}</button> : null}
      </div></div>
    <div className="workspace-grid"><div className="workspace-editor-column"><div className="subtitle-canvas"><div className="canvas-heading"><h3>原文与译文</h3></div>
        {task.agent?.total ? <AgentProgress key={task.id} task={task} backendUrl={backendUrl} onDirtyChange={onDirtyChange}/> : <p className="editor-empty">{task.stage_detail || '识别完成后显示对白原文。'}</p>}
      </div></div>
      <aside className="agent-inspector"><div className="inspector-heading"><h3>处理进度</h3><b>{progress}%</b></div>
        <div className="agent-summary"><strong>{task.stage_detail || task.message}</strong><div className="agent-progress-value" role="progressbar" aria-label="任务进度" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}><span style={{width:`${progress}%`}}/></div><span>{stageLabel(task.stage)}</span></div>
        <div className="agent-route"><ol>{route.map(step => <li key={step.label} className={step.done ? 'done' : ''}>{step.label}</li>)}</ol></div>
        <div className="row-actions">{task.artifacts?.some(a => a.kind === 'original') ? <button disabled={downloading} onClick={() => void download('original')}><Download size={15}/>原文字幕</button> : null}{completed ? <button disabled={downloading} onClick={() => void download('translated')}><Download size={15}/>下载结果</button> : null}</div>
        {task.output_path ? <p className="agent-source">{task.output_path}</p> : null}{message ? <p role="status">{message}</p> : null}
      </aside></div>
  </section>;
}
