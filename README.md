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
- **单轨证据与语义翻译**：只保留一份 ASR 原文证据；系统先重建连续话语、提取整片上下文，再并行翻译、独立核对并按可读速度生成中文字幕。
- **可选翻译**：可关闭“是否翻译”，只生成整理后的原文字幕。
- **全新字幕工作室**：工作台、任务与结果、翻译服务、处理偏好四个页面，支持深色与窄窗口布局。
- **可恢复 Agent**：每个话语单元独立保存；服务、结构或核对失败只影响对应子集，完整译文、草稿、核对报告和继续处理入口始终可追溯。
- **独立服务库**：服务编辑抽屉、连接验证、首选与有序备用、请求与输出预算，密钥操作显式保存。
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
| Translation | OpenAI-compatible JSON completions, ordered fallback services |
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

### Desktop Shortcut

本机桌面入口可使用以下脚本配置。脚本会识别 OneDrive 重定向的桌面、备份已有快捷方式，并统一程序路径、工作目录和独立 ICO：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_local_shortcut.ps1
```

图标同时覆盖桌面 EXE、桌面快捷方式、标题栏和浏览器页签。旧快捷方式备份位于 `%LOCALAPPDATA%\VideoSubtitle\shortcut-backups`；本机服务与密钥仍保存在 `release/config.json`。

## How To Use

1. 在“翻译服务”中配置连接地址、模型 ID 和鉴权，验证连接后保存；按需要设置首选与备用顺序。
2. 在“处理偏好”中设定默认语言、识别模型、上下文范围、翻译要求和术语表，并保存。
3. 在“工作台”选择单个文件或批量目录。桌面端支持拖入文件，浏览器端可选择本机路径；素材类型自动判断。
4. 确认本次识别模型、原文语言与内容语境，然后创建任务。
5. 在“任务与结果”查看进度和错误、暂停或取消任务、下载原文及译文。

服务编辑器将“连接与鉴权”和“请求与输出”分开配置。每批字幕条数、请求字符和输出 Tokens 都有上限；推理与译文共享输出预算，预算不足的截断响应不会发布。通用表达要求在“处理偏好”中设置，服务特有指令会放在管线完整性约束之前。

如果视频已经完成 ASR，但远程翻译阶段失败，可以直接复用保留的 ASR JSON 继续后处理，不重新读取视频或运行 ASR：

```powershell
python scripts\reprocess_subtitle_json.py --config C:\path\to\config.json --source-json C:\path\to\asr.json --media C:\path\to\movie.mp4 --profile my-service --content-profile jav
```

单音轨流程直接翻译原始字幕：相邻原文、有限的已完成译文和术语表作为只读上下文。模型只返回编号与译文，程序还原时间轴。输出校验失败时按服务链尝试，纯输出错误允许最多三层二分重试；网络故障不会触发拆分。完成的识别保存在 speech-cache 下，已审校分组保存在 translation-cache 下。只有需要复听的字幕会局部重译，不重写整组。使用相同素材、翻译设置再次提交时自动复用，修改提示词、模型、词表或原文会使用不同缓存。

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

## Single-Track Workflow

音视频只使用所选 ASR 作为识别主线，审校需要具体音频证据时最多局部复听一次。已有 SRT 跳过识别。原文经过本地规范化后，统一执行“上下文翻译 → 自动审校与局部复听 → 完整性校验 → 导出”。旧配置和 API 请求中的 basic / advanced 值仍可读取，均归一为 single_track，不会恢复多轨识别。

- **上下文翻译**：直接理解原始识别文本，不生成独立纠正稿；保留语气、否定和不确定表达，不能补写对话。
- **翻译质量设置**：相邻上下文可设为每侧 0–20 条；翻译要求最多 8000 字符；术语表最多 200 项。设置保存后仅影响新任务。
- **内容语境**：选择 JAV 时，两阶段都会附加对应语境规则。
- **产物追溯**：保留原文与译文 JSON/SRT，成功分组原子落盘。模型不能增删、重排或重定时字幕。思考输出截断时，只在当前任务关闭思考重试，不扩大输出预算、不更改保存的服务配置。
- **安全输出**：最终视频字幕原子发布到素材旁；未知或被用户编辑过的同名字幕不会静默覆盖。

关闭“是否翻译”时仅生成原文，不连接远程服务。本阶段采用受控的两阶段请求管线，自建字幕翻译 Agent 属于后续工作。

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

当前开发版本：`0.2.6`（尚未公开发布）

最新公开版本：[`v0.1.3`](https://github.com/Zenith-Angle/VideoSubtitle/releases/tag/v0.1.3)

### 0.2.6

- 翻译 Agent 在全量独立审校后，只将仍有明确缺陷的话语送入最多两轮的上下文自动打磨；合格句、原文歧义和无变化结果会分别提前停止。
- 审校结果新增准确性、流畅度、风格与术语问题、质量分、逐轮版本和停止原因；中断恢复时从每条已保存的下一轮继续。
- 自动打磨默认开启，并设有候选数量与轮次预算；设置页可调整轮数，任务工作区显示质量通过、自动打磨和原文存疑数量。
- 原文证据不足的字幕仍优先定点复听并保留核对提示，不允许多轮润色把听写歧义改写成未经支持的确定内容。

### 0.2.5

- 日语 JAV 视频默认使用 Whisper Large V3 质量优先识别；用户显式选择其他模型时仍尊重任务设置。
- 翻译 Agent 新增日语断词重建、全量独立审校和疑难片段定点复听，原始 ASR 与复听候选分别留档。
- 远程模型请求记录真实重试次数与 HTTP 状态；服务不可用时保留可恢复检查点并显示具体原因。
- 中文字幕按完整语义分句，并采用每行最多 16 个紧凑字符、每块最多两行的可读布局。
- 工作台界面重构为默认浅色并支持深色主题，集中呈现任务阶段、质量提示和输出结果。

### 0.2.4

- 默认翻译流程改为语义话语 Agent：ASR 原始 cue 只作为证据，翻译单元与最终显示 cue 分离，避免把切碎的日语逐条直译成中文残句。
- 新增整片上下文简报、证据约束术语、并行分块翻译、全量独立核对和语言通用发布质检；JAV 语境只追加领域语域规则，不绑定具体视频或台词。
- 检查点按话语保存。远端服务中断、单批 JSON 异常和备用服务不可用时保留已完成结果，只拆分失败子集，并可在应用重启后继续。
- 最终字幕按完整中文分句布局，自动利用相邻静音时间控制阅读速度；另存原文、草稿、布局审计和核对报告。
- 任务卡展示面向用户的阶段、进度、警告与介入入口，不要求用户阅读模型对话或底层异常。
- SenseVoice 缓存命中时跳过重复音频提取和识别。

### 0.2.3

- 字幕 Agent 根据逐句状态选择翻译、局部修复、审校和复听；已经完成的句子不会因为其他句子的校验失败而被丢弃。
- 翻译初稿与审校结果分别持久化；服务故障有限重试，无法自动解决时进入“待处理”，保留原文下载和继续处理入口。
- 任务列表显示完成、待审校、待修复计数；执行过程默认折叠。可以查看并修正问题字幕，随后由 Agent 自动复核。
- 应用重启恢复任务记录；恢复执行会验证源文件和翻译策略，复用匹配的识别与翻译检查点。
- SenseVoice 聚合字幕时保留逐词时间证据，修复局部复听无法获得原词的问题。
- 运行机制和恢复边界见 [字幕 Agent 设计](docs/adr/subtitle-agent.md)。

### 0.2.2

- 默认使用本地 Whisper Large V3（Turbo 作为可选模型保留），按有限音频窗口识别，保留词级时间轴。
- 翻译后自动检查问答、人称、否定及遗漏，必要时内部复听；直接输出中文字幕。
- 保存完整识别和已审校分组，重新创建相同文件任务可复用进度；记录实际 token 用量。

### 0.2.1

- 取消基础/进阶分级与三轨识别，统一为单音轨纠正翻译。
- 全面重构四页面工作室、服务库和配置编辑，新增上下文、翻译要求与术语表。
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
