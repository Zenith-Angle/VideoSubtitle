# VideoSubtitle

VideoSubtitle 是一个本地字幕生成与翻译工作台，提供桌面 UI、FastAPI 后端、ASR 转写、字幕整理和多 LLM 翻译链路。

## 功能

- 支持视频、音频、SRT 字幕和批量目录任务。
- 音视频输入会通过 `ffmpeg` 转为 16k mono wav 后进入 ASR。
- 支持 `mp3/wav/m4a/m4s/aac/flac/ogg/opus/wma/aiff/aif` 等常见音频格式。
- 识别后先整理字幕时间轴，再按配置翻译。
- 设置页的普通配置即时生效；LLM Profile 编辑需要点击保存后生效。
- 可关闭“是否翻译”，只生成整理后的原文字幕。

## 本地运行

```powershell
pip install -r requirements.txt
python -m video_subtitle.main
```

前端开发：

```powershell
cd frontend
npm install
npm run dev
```

## 本地构建

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -SkipInstall -Force
```

构建产物会刷新到 `release/`。`release/config.json` 属于本机运行配置，可能包含 API Key，已被 `.gitignore` 排除，不应提交到 Git。

## 安全说明

- 不要提交 `release/config.json`、`.env*`、`models/`、`release/embedded-python/`、`cache/` 或 `logs/`。
- 对外发布前应使用脱敏后的独立发布包，确认所有 `api_key`、token、password 等字段为空。
- 默认配置中的 API Key 为空，用户需要在本机设置页自行填写。
