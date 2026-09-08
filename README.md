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
- **单轨识别与上下文翻译**：音视频仅运行所选 ASR 一次；基础模式直接翻译，进阶模式先纠正同一份原文再翻译。两阶段均按服务限制分段并保留时间轴。
- **可选翻译**：可关闭“是否翻译”，只生成整理后的原文字幕。
- **多翻译 Profile**：支持主翻译与 fallback 链，LLM Profile 单独保存生效。
- **本地配置安全边界**：本机 `release/config.json` 可保留 API Key；公开发布包不会复制该文件。
- **会话隔离与密钥脱敏**：REST/WS 使用进程级会话，配置读取只返回凭据是否已配置及其来源。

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

公开发布包不包含本机 `config.json`、缓存、日志或模型。首次运行后需要在设置页填写自己的 LLM Profile、API Key 或本地模型路径。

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

`-SkipInstall` 是本机快速构建：它先检查并复用已有 `release/embedded-python`，即使同时传入 `-Force` 也不会清空其依赖；不会自动补齐缺失的 Python DLL、标准库或 provider 依赖。公共包会写入 `RUNTIME-NOTICE.txt` 标明 `embedded` 或 `thin-local`；只有前者才包含完整 Python 标准运行时。模型资产和可选 ASR provider 仍需单独准备。Tauri 生成的 MSI/NSIS 仅证明桌面壳完成构建，不等同于已经验证离线自包含安装。

## How To Use

1. 打开桌面应用或访问后端托管的前端页面。
2. 在任务创建区域选择输入类型：视频、音频、字幕或批量。
3. 桌面端拖入或选择输入路径；外部 UI 通过本机路径浏览器选择，或直接填写后端所在本机的完整路径。
4. 在配置页选择 ASR Preset、源语言、目标语言和是否翻译。
5. 在“翻译服务”中新增服务，填写服务名称、模型名称、模型 ID、Base URL 和 API Key；测试通过后保存，或直接“保存并设为主要”。
6. 创建任务并等待输出。

远程服务的高级设置包含单次字幕条数、单次请求字符、最大输出 Tokens、Thinking 和 Reasoning effort。基础模式会按服务限制分段，并把前后字幕作为只读上下文；模型只能修改文本，cue ID、顺序和时间戳必须完整保持。HTTP 成功但结构不完整的响应会进入下一 fallback，而不会发布残缺字幕。

如果视频已经完成 ASR，但远程翻译阶段失败，可以直接复用保留的 ASR JSON 继续后处理，不重新读取视频或运行 ASR：

```powershell
python scripts\reprocess_subtitle_json.py --config C:\path\to\config.json --source-json C:\path\to\asr.json --media C:\path\to\movie.mp4 --profile my-service --content-profile jav
```

进阶模式的原文纠正和翻译共用受限分段契约：相邻字幕仅作为只读上下文，模型只能修改当前字幕文本。丢条、重复、乱序、改时间和截断响应会判为失败并尝试已配置的备用服务。原始识别结果和纠正结果分别保留。

输出规则：

- 视频翻译结果固定发布为输入目录旁的精确同名字幕，例如 `movie.mp4` 对应 `movie.srt`；音频和字幕任务沿用安全的 `chinese_srt_path` 命名。
- 原文、ASR 候选、整理/校正 SRT、JSON 和 artifact sidecar 全部保存在专用的 `字幕临时文件` 树中。该目录会保留用于复查，批量扫描会主动剪枝，不会把其中的文件当成输入。
- 任务创建中的“临时文件位置”只选择临时树的上级目录；留空时在输入目录创建 `字幕临时文件`。外部 UI 与桌面端共用同一条本机任务执行链，可通过本机路径浏览器或手工输入绝对路径；媒体不会经过浏览器上传，也不会复制到上传缓存。
- 翻译开启时会写出目标中文字幕文件，例如 `movie.srt`。
- 翻译关闭时任务输出指向整理后的原文字幕，不生成中文字幕文件。

## Architecture

```mermaid
flowchart LR
    UI["Tauri + React UI"] --> API["FastAPI backend"]
    API --> Task["TaskRegistry / BatchRegistry"]
    Task --> Media["AudioService\nffmpeg / ffprobe"]
    Task --> SubtitleInput["SRT input"]
    Media --> PrimaryASR["Selected ASR: one pass"]
    SubtitleInput --> Normalize["Local JSON normalization"]
    PrimaryASR --> Normalize
    Normalize --> Decision{"translation.enabled?"}
    Decision -- "No" --> Artifacts["Temporary artifact tree"]
    Decision -- "Yes" --> Mode{"workflow mode"}
    Mode -- "basic" --> Translate["Contextual chunk translation"]
    Mode -- "advanced" --> Correct["Single-source text correction"]
    Correct --> Translate
    Translate --> Artifacts
    Artifacts --> Publish["Exact final subtitle publisher"]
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
- `.env*`、`models/`、`release/embedded-python/`、`cache/`、`logs/`、`.tmp-tests/`、`artifacts/` 默认被忽略。
- 对外发布包前，应使用 `build_public_release.ps1` 生成独立目录，并检查 `RUNTIME-NOTICE.txt`。
- 默认配置中的 API Key 为空，公开仓库不包含个人凭证。
- 配置读取与导出接口不返回 API Key；服务接口使用显式的“保留、替换、清除”凭据动作，避免空值误删密钥。

## Supported Inputs

| Type | Extensions |
| --- | --- |
| Video | `mp4`, `mkv`, `avi`, `mov`, `webm`, `flv`, `wmv` |
| Audio | `mp3`, `wav`, `m4a`, `m4s`, `aac`, `flac`, `ogg`, `opus`, `wma`, `aiff`, `aif` |
| Subtitle | `srt` |
| Batch | Directory containing supported files |

实际解码能力取决于本机 `ffmpeg` 构建支持。

## Basic And Advanced Workflows

基础和进阶工作流共享同一份单轨原文 JSON，差异只在纠正与翻译阶段：

- **基础模式**：媒体使用用户选择的单一路 ASR；已有 SRT 直接进入本地规范化。系统完成确定性的合并、切分与 JSON 转换后，按服务上限分段翻译，并提供相邻上下文。
- **进阶模式**：支持音视频和 SRT。音视频只识别一次，先按相邻上下文保守纠正原文，再将纠正结果翻译成中文。原文、纠正和译文均可追溯，两个阶段都不能增删字幕或改时间轴。
- **内容标签**：选择 `JAV` 时，校正与翻译请求都会附加对应的内容语境规则。
- **可审计产物**：ASR 候选、原文、校正结果、译文的 JSON/SRT 和 sidecar 都保存在 `字幕临时文件` 树中。
- **最终发布**：视频任务只把完成后的精确同名 `.srt` 原子发布到源视频旁；未知或被用户修改的同名目标不会被静默覆盖。

LLM 请求包含当前字幕片段及相邻上下文。需要完全本地处理时，应关闭远程翻译，或配置本地兼容的 completion 服务。

## Remote Translation Services

设置页把常规设置与翻译服务分别保存。翻译服务列表直接展示当前主要服务、模型和凭据状态；新增或编辑服务在独立对话框中完成，低频网络参数收纳在“高级设置”，备用链默认折叠。每个 OpenAI Chat Completions 兼容服务支持自定义：

- API 根地址（Base URL），例如 `https://api.example.com/v1`；不要填写完整的 `/chat/completions` 地址。
- 服务名称：只用于标识这组本地配置。
- 模型名称（`model_name`）：只用于界面展示。
- 模型 ID（`model_id`）：实际发送给 provider 的模型值。
- Bearer API Key，或无需鉴权的本地兼容服务。
- API Key 环境变量名、请求超时、网络重试次数、Thinking 和 Reasoning 参数。

主/备用链只接受当前统一 JSON 管线可执行的 OpenAI-compatible Profile。内置 `local_ct2_nllb` 仍可用于旧本地翻译路径，但不会被静默加入或跳过于该远程链路。

公网地址必须使用 HTTPS。HTTP 只允许显式开启后的 `localhost`、loopback IP 或 `host.docker.internal`；远程请求不会跟随重定向。Base URL 中的 `/v1` 等子路径会原样保留，应用只在末尾追加 `/chat/completions`。

更推荐在启动应用前设置环境变量，并在 Profile 中只保存变量名。直接输入 API Key 是为了兼容 0.1.x 配置，会以明文写入本机 `config.json`，当前版本不提供 Keychain 加密存储。读取配置、导出配置和错误响应不会返回真实 Key。

“测试连接（可能计费）”可在保存前测试当前草稿，也可测试已保存服务。它只向单个服务发送一次固定短请求，不会发送字幕内容、自动重试或尝试备用链。修改 Base URL、模型 ID、鉴权或其他请求字段后，旧的成功状态立即失效。该请求仍可能被 provider 计费。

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

当前开发版本：`0.2.0`（尚未发布）

最新公开版本：[`v0.1.3`](https://github.com/Zenith-Angle/VideoSubtitle/releases/tag/v0.1.3)

### 0.2.0

- 移除三轨识别，基础/进阶共用所选 ASR 的一次识别；SRT 同样支持进阶纠正。
- 纠正和翻译按服务预算分段，保留 ID、顺序、时间轴，拒绝丢条、重复和截断结果。
- 冻结任务配置，关闭翻译时不依赖远程服务；失败和取消时保留原文、不发布不完整译文。
- 修复快速构建清空 Python 依赖、转换失败遗留临时音频，以及界面错误反馈丢失。

### 0.1.4

- 新增可自定义 Base URL、API Key、环境变量引用和 Model Name 的远程翻译 Profile。
- 新增主 Profile 与有序 fallback 配置，基础和进阶任务都会冻结并使用实际选定链路。
- 新增显式计费提示的真实连接测试，以及禁止重定向、HTTPS/本机 HTTP 门禁和有限网络重试。
- 配置格式升级到 v2；旧配置迁移前自动保留 `.pre-v2.bak`，且不删除已有凭据。

### 0.1.3

- 支持常见音频格式直接输入。
- 支持 `.m4s` 音频任务推断。
- 设置页使用显式保存，失败时保留草稿并显示错误。
- 新增“是否翻译”开关。
- 公开 Release 使用独立脱敏发布包，并显式标注运行时完整性。
- 新增基础/进阶工作流，可在任务创建时独立选择。
- 基础模式采用单轨 ASR 与上下文翻译；进阶模式对同一份原文先纠正再翻译。
- 新增 `JAV` 内容标签，为全文校正与翻译附加专用语境规则。
- 中间 JSON/SRT/sidecar 统一进入 `字幕临时文件`，视频旁只发布完成后的精确同名字幕。
- 更新应用品牌图标及前端、Tauri 和 release 静态资源。
- 默认使用 SenseVoice 自动识别，并支持任务级切换日语和其他 ASR preset。

## License

This project is licensed under the [MIT License](LICENSE).
