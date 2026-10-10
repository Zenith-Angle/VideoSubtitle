# VideoSubtitle

本地视频、音频和 SRT 的字幕生成与翻译工作台。当前开发版本：`0.3.0`。

## 唯一处理流程

**准备音频 → 单次 ASR → 本地断句 → 带上下文直接翻译 → 本地排版 → 发布 SRT。**

音视频使用所选 ASR 模型运行一次，保存包含词时间戳的原始证据。断句使用标点、停顿和真实词时间，不修改听写文本。翻译单元允许保留完整句子；最终显示字幕按长度、标点和来源词边界排版，两者不必一一对应。

模型只返回全局编号与译文，不修改原文或时间。每次请求都包含有限的前后原文、用户术语表和翻译要求，并受字幕条数、请求字符及输出 tokens 预算限制。持续发声使用简短的目标语言拟声表达，避免把 ASR 的几百个重复字符机械展开。

成功译文立即保存。丢失编号、重复编号、无效 JSON 或截断响应只重试失败子集，次数有界；网络故障按服务回退链处理，不能引发逐条请求风暴。任务可以暂停、取消、重启恢复，并下载已完成部分。完整覆盖后才发布最终字幕。

0.3.0 已移除原文校正、全片故事/角色推断、独立审校、多轮打磨、局部复听修订、重复的流式草稿，以及基础/高级/语义模式并存的旧流程。旧模式名称仍可作为输入读取，统一进入 `direct` 流程。旧任务记录和已有字幕不会删除。

## 运行

Python 3.12+、FFmpeg / FFprobe。本地 ASR 模型需要预先准备，不在任务执行时自动下载。

```powershell
pip install -r requirements.txt
$env:VIDEOSUBTITLE_SESSION_TOKEN = [guid]::NewGuid().ToString('N')
python -m video_subtitle.main --config release/config.json
```

后端默认地址为 `http://127.0.0.1:18923`，同时提供浏览器界面。桌面应用使用 Tauri 2 + React；REST 和 WebSocket 使用进程级会话凭据，服务配置接口不返回保存的密钥。

```powershell
cd frontend
npm ci
npm run dev
```

在“翻译服务”配置 OpenAI Chat Completions 兼容服务，并设置首选与备用顺序；“处理偏好”只保存语言、上下文、批次、排版及术语要求。远程翻译只提交文本，不上传视频。只生成原文时不需要翻译服务。

ASR 支持 faster-whisper Large V3 / Turbo、SenseVoice 和 WhisperX。默认使用完整 Large V3。未接入主链路的旧本地 NLLB/OPUS 翻译实现已经移除；本地 LLM 可通过兼容的 Chat Completions 服务连接。

## 输出与恢复

- 视频的最终字幕位于素材旁，例如 `movie.mp4` → `movie.srt`。
- 原文、原始 ASR、翻译单元、显示字幕映射、恢复点和运行摘要保存在 `字幕临时文件/<素材标识>/`。
- 已有 SRT 保留用户时间轴，包括有实际意义的重叠字幕；不套用 ASR 词时间排版。
- 仅自动替换本应用拥有且内容未被外部修改的字幕，普通用户文件受发布保护。历史版本备份保留在发布记录目录。
- 同素材、同识别设置复用原始 ASR；翻译身份包含原文、上下文、术语、目标语言、提示及实际服务配置。修改这些内容会使用新的翻译缓存。
- 处理参数随任务保存；重新启动后仍使用原任务参数。服务凭据保留在配置中，允许修复连接后继续执行，不写进任务记录。

直接从保存的原始 ASR 或字幕 JSON 恢复翻译：

```powershell
python scripts/reprocess_subtitle_json.py --config release/config.json --source-json C:\path\to\asr.json --media C:\path\to\movie.mp4 --profile deepseek_flash --content-profile jav
```

显示字幕拆分使用真实词边界作单调映射，属于确定性的时间分配，并不等同于针对译文的声学强制对齐。原始 ASR 始终可回读。排版报告公开重叠、多行和阅读速度统计；无参考听写的样本运行不能证明日语识别和翻译逐句完全准确。

## 架构

```mermaid
flowchart LR
    UI[Tauri / React] --> Registry[TaskRegistry]
    Registry --> Pipeline[TaskService]
    Media[视频 / 音频] --> Audio[AudioService]
    Audio --> ASR[单次 ASR / SpeechCache]
    SRT[已有 SRT] --> Units[CueBuilder 翻译单元]
    ASR --> Units
    Units --> Translation[BatchTranslator / JSON 服务]
    Translation --> State[有效结果 / 恢复点]
    State --> Layout[CueBuilder 显示排版]
    Layout --> Publish[FinalSubtitlePublisher]
    Pipeline --> Audio
    Pipeline --> Translation
    Publish --> Output[原文 / 译文 SRT]
```

核心职责：

| 文件 | 职责 |
| --- | --- |
| `services/media_pipeline.py` | 唯一媒体/SRT 主链路、阶段控制和发布 |
| `services/cue_builder.py` | 翻译单元与显示字幕分工、来源时间映射 |
| `services/batch_translator.py` | 有界直接翻译、验证、失败子集重试和恢复 |
| `services/speech_cache.py` | 原始 ASR 的内容身份、校验与回读 |
| `services/task_service.py` | 任务状态、持久化、暂停/取消/恢复 |
| `infra/completion_clients.py` | 服务鉴权、请求预算与有序回退 |
| `services/artifact_service.py` | 文件归属、原子发布、外部修改保护 |

设计依据、固定开源提交及验收状态见 [全流程重构记录](docs/refactor-status.md) 与 [直接字幕工作流 ADR](docs/adr/0003-direct-subtitle-workflow.md)。

## 验证与本机构建

```powershell
python -m pytest -q
cd frontend
npm run typecheck
npm test
cd ..
python scripts/validate_release_source.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_release.ps1 -SkipInstall -Force
```

构建会更新本机 `release/VideoSubtitle.exe`、前端和嵌入式后端。`-SkipInstall` 复用并验证已有 Python 运行时。GUI 验收使用真实浏览器或桌面操作，不以组件单元测试替代。

本机 `release/config.json` 可能包含用户密钥，不能提交或放入公开包。公开发布需要独立的 `scripts/build_public_release.ps1` 脱敏流程，本次本地重构不自动发布到 GitHub。

## License

[MIT](LICENSE)。研究参考 VideoLingo、pyvideotrans 和 WhisperX 的工作流原则，未复制其应用实现代码。
