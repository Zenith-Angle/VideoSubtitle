# VideoSubtitle

> Local-first subtitle generation and translation workbench for video, audio and SRT files.

[![Release](https://img.shields.io/github/v/release/Zenith-Angle/VideoSubtitle?label=release)](https://github.com/Zenith-Angle/VideoSubtitle/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tauri](https://img.shields.io/badge/Tauri-2.x-24C8DB?logo=tauri&logoColor=white)](frontend/src-tauri/tauri.conf.json)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=111)](frontend/package.json)

VideoSubtitle 是一个本地优先的字幕生成与翻译桌面工作台。它面向需要从视频或音频中快速提取字幕、整理时间轴、再翻译成中文字幕的个人工作流：输入媒体文件或已有 SRT，系统会自动完成音频准备、ASR 识别、字幕整理、翻译和结果输出。

项目当前重点不是云端协作平台，而是一个可在本机运行、可验证、可脱敏发布的桌面工具。

## Highlights

- **多输入格式**：支持视频、音频、SRT 字幕和批量目录任务。
- **常见音频直输**：支持 `mp3`、`wav`、`m4a`、`m4s`、`aac`、`flac`、`ogg`、`opus`、`wma`、`aiff`、`aif`。
- **统一 ASR 链路**：音视频通过 `ffmpeg` 转为 16k mono wav，再进入 ASR。
- **字幕后处理**：识别或导入字幕后先整理时间轴、切分长句，再进入翻译阶段。
- **可选翻译**：可关闭“是否翻译”，只生成整理后的原文字幕。
- **多翻译 Profile**：支持主翻译与 fallback 链，LLM Profile 单独保存生效。
- **本地配置安全边界**：本机 `release/config.json` 可保留 API Key；公开发布包需要单独脱敏。
- **会话隔离与密钥脱敏**：REST/WS 使用进程级会话，配置读取只返回密钥掩码。

## Tech Stack

| Layer | Stack |
| --- | --- |
| Desktop shell | Tauri 2, Rust |
| Frontend | React 18, TypeScript, Vite, lucide-react |
| Backend API | Python 3.12+, FastAPI, Uvicorn, Pydantic |
| ASR providers | faster-whisper, FunASR / SenseVoice, WhisperX |
| Media processing | ffmpeg / ffprobe |
| Translation | OpenAI-compatible completions, local CTranslate2 / NLLB, fallback translation clients |
| Packaging | Tauri bundle, PowerShell release scripts, embedded Python runtime |
| Tests | pytest, TypeScript typecheck |

## Purpose

VideoSubtitle 解决的是一个具体的本地字幕流水线问题：

1. 把视频或音频输入转换为稳定的 ASR 输入。
2. 从 ASR 输出或已有 SRT 中整理出更适合阅读和翻译的字幕。
3. 使用本地或远端 LLM/翻译模型批量翻译字幕。
4. 输出原文 sidecar 与中文字幕文件，便于继续编辑、校对或播放。

适用场景：

- 本地视频/音频资料生成字幕。
- 已有 SRT 的整理和翻译。
- 需要在本机保留模型、缓存和 API Key 的字幕处理工作流。
- 需要公开发布工具但不泄露本机凭证的桌面应用项目。

## Quick Start

### Use A Release Build

下载最新版本：

- [GitHub Releases](https://github.com/Zenith-Angle/VideoSubtitle/releases)

公开发布包使用脱敏配置。首次运行后需要在设置页填写自己的 LLM Profile、API Key 或本地模型路径。

### Run Backend Locally

```powershell
pip install -r requirements.txt
$env:VIDEOSUBTITLE_SESSION_TOKEN = [guid]::NewGuid().ToString("N")
python -m video_subtitle.main
```

默认服务地址：

```text
http://127.0.0.1:18923
```

常用健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:18923/api/health
$headers = @{ "X-VideoSubtitle-Token" = $env:VIDEOSUBTITLE_SESSION_TOKEN }
Invoke-RestMethod http://127.0.0.1:18923/api/config/asr/engines -Headers $headers
```

桌面版会自动创建随机会话凭据，并通过 Tauri command 交给前端；凭据不会进入 URL、日志或发布产物。浏览器开发模式和后端托管的同源页面通过受限 session bootstrap 建立会话。除健康检查外，REST 和 WebSocket 都需要有效会话。

### Run Frontend In Development

```powershell
cd frontend
npm install
npm run dev
```

### Build Local Release

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -SkipInstall -Force
```

构建会刷新本机 `release/` 目录。`release/config.json` 属于本机运行配置，可能包含 API Key，默认不进入 Git。

`-SkipInstall` 是本机快速构建：它复用已有 `release/embedded-python`，不会自动补齐缺失的 Python DLL、标准库或 provider 依赖。公共包会写入 `RUNTIME-NOTICE.txt` 标明 `embedded` 或 `thin-local`；只有前者才包含完整 Python 标准运行时。模型资产和可选 ASR provider 仍需单独准备。Tauri 生成的 MSI/NSIS 仅证明桌面壳完成构建，不等同于已经验证离线自包含安装。

## How To Use

1. 打开桌面应用或访问后端托管的前端页面。
2. 在任务创建区域选择输入类型：视频、音频、字幕或批量。
3. 拖入文件，或通过文件选择器选择输入路径。
4. 在配置页选择 ASR Preset、源语言、目标语言和是否翻译。
5. 配置 LLM Profile：
   - 普通设置修改后即时保存。
   - LLM Profile 字段需要点击“保存 LLM 配置”后生效。
6. 创建任务并等待输出。

输出规则：

- 视频翻译结果固定发布为输入目录旁的精确同名字幕，例如 `movie.mp4` 对应 `movie.srt`；音频和字幕任务沿用安全的 `chinese_srt_path` 命名。
- 原文、ASR 候选、整理/校正 SRT、JSON 和 artifact sidecar 全部保存在专用的 `字幕临时文件` 树中。该目录会保留用于复查，批量扫描会主动剪枝，不会把其中的文件当成输入。
- 任务创建中的“临时文件位置”只选择临时树的上级目录；留空时在输入目录创建 `字幕临时文件`。浏览器上传没有本地原始目录，最终字幕保存在受管上传 output 根。
- 翻译开启时会写出目标中文字幕文件，例如 `movie.srt`。
- 翻译关闭时任务输出指向整理后的原文字幕，不生成中文字幕文件。

## Architecture

```mermaid
flowchart LR
    UI["Tauri + React UI"] --> API["FastAPI backend"]
    API --> Task["TaskRegistry / BatchRegistry"]
    Task --> Media["AudioService\nffmpeg / ffprobe"]
    Media --> ASR["ASRService\nfaster-whisper / SenseVoice / WhisperX"]
    ASR --> Subtitle["SubtitleService\nparse / normalize / write SRT"]
    Subtitle --> Decision{"translation.enabled?"}
    Decision -- "No" --> Output["Original / cleaned SRT"]
    Decision -- "Yes" --> Translate["TranslationService\nprofile + fallback chain"]
    Translate --> Cache["Checkpoint / cache"]
    Cache --> Output
```

核心目录：

```text
video_subtitle/
  api/             FastAPI app, routes, schemas and websocket streams
  config/          default config, runtime config manager and path resolver
  domain/          enums, interfaces and task models
  infra/           ASR providers, model asset checks and translation clients
  services/        audio, ASR, subtitle, translation, task and batch services
  utils/           logging, file utilities and secret helpers

frontend/
  src/             React UI and API client
  src-tauri/       Tauri desktop shell and backend supervisor

scripts/
  build_release.ps1              local release builder
  prepare_embedded_python.ps1    embedded Python runtime preparation
  check_model_assets.py          model asset validation
```

## Configuration And Security

默认配置位于：

```text
video_subtitle/config/default_config.json
```

本机运行配置位于：

```text
release/config.json
```

安全边界：

- `release/config.json` 可能包含 API Key，不应提交。
- `.env*`、`models/`、`release/embedded-python/`、`cache/`、`logs/` 默认被忽略。
- 对外发布包前，应使用 `build_public_release.ps1` 生成独立目录，并检查 `RUNTIME-NOTICE.txt`。
- 默认配置中的 API Key 为空，公开仓库不包含个人凭证。
- 配置读取接口只返回 API Key 掩码；未修改的掩码在保存时会保留本机真实密钥。

## Supported Inputs

| Type | Extensions |
| --- | --- |
| Video | `mp4`, `mkv`, `avi`, `mov`, `webm`, `flv`, `wmv` |
| Audio | `mp3`, `wav`, `m4a`, `m4s`, `aac`, `flac`, `ogg`, `opus`, `wma`, `aiff`, `aif` |
| Subtitle | `srt` |
| Batch | Directory containing supported files |

实际解码能力取决于本机 `ffmpeg` 构建支持。

## Advanced ASR Consensus

进阶媒体任务使用可审计的多路识别与保守共识，不把三个模型当作等权真值：

- 用户选择的 ASR 是主时间轴；日语任务还会运行 SenseVoice `auto` 候选和一个诊断候选。
- 三份原始候选以 `*_asr-<n>_<preset>.srt` 写入输出目录并生成 sidecar。候选按时间重叠对齐，不按 cue 序号硬拼。
- 主时间轴必须通过严格的整轨结构门禁；辅助轨若只在局部出现长段、循环重复或重叠，则降级为逐窗口准入，只有与当前时间窗重叠且局部健康的 cue 才会提交给 LLM。
- 至少两条轨在当前窗口可用时，LLM 才能逐 cue 纠错；每项改写必须引用真实的非主轨 cue，且新文本必须得到局部文本相似性支持，否则回退主轨。
- LLM 永远不能修改时间轴或输出条数。共识原文继续使用项目约定的 `_jp.srt` 后缀，语言元数据使用 `ja`，再进入保真翻译。
- 共识 cache 绑定音频内容 SHA-256、完整轨道时间/文本、ASR 参数和 LLM 身份。损坏、取消或请求失败不会留下可命中的部分结果。
- 进阶共识会把健康 ASR 文本提交给配置的远程 LLM。需要完全本地处理时，应使用基础工作流或本地 completion profile。

已有 SRT 输入仍可运行保守的单源异常规划；预测补写和翻译后自然化默认关闭。翻译层还会拒绝连续源文回显和大段目标语言残留，失败批次只做有限二分重试，不能写入 cache/checkpoint。

## Development

Run tests:

```powershell
python -m pytest
```

Run frontend typecheck:

```powershell
cd frontend
npm exec tsc -- --noEmit
```

Run frontend tests:

```powershell
cd frontend
npm run test
```

Build frontend:

```powershell
cd frontend
npm run build
```

Run release source checks without touching release artifacts:

```powershell
python scripts/validate_release_source.py
```

Evaluate an SRT without changing it:

```powershell
python scripts/evaluate_subtitle_quality.py .\example.srt --target-language zh
```

Compare a regenerated subtitle with a fixed baseline and fail on measurable regressions:

```powershell
python scripts/evaluate_subtitle_quality.py .\candidate.srt --baseline .\baseline.srt --target-language zh --fail-if-worse
```

Build a sanitized public package from the local release with an allowlist and secret scan:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_public_release.ps1 -Force
```

The public package is written only under `artifacts/`; local `config.json`, cache and logs are never copied.

`requirements-runtime.txt` 定义发布包的核心运行能力。SenseVoice/FunASR 和 WhisperX 是可选 provider；只有对应依赖和模型资产都存在时，模型状态页才会报告可用。

## Release Notes

当前公开版本：`0.1.3`

- 支持常见音频格式直接输入。
- 支持 `.m4s` 音频任务推断。
- 设置页使用显式保存，失败时保留草稿并显示错误。
- 新增“是否翻译”开关。
- 公开 Release 使用独立脱敏发布包，并显式标注运行时完整性。
- 新增基础/进阶工作流，可在任务创建时独立选择。
- 进阶媒体任务新增三路 ASR 审计、结构门禁、证据约束的 LLM 共识和翻译回显保护。
- 默认使用 SenseVoice 自动识别，并支持任务级切换日语和其他 ASR preset。

## License

This project is licensed under the [MIT License](LICENSE).
