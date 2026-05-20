"""用项目实际 prompt 格式测试 DeepSeek 大批量翻译。"""
import json
import re
import time
from pathlib import Path

import httpx

from video_subtitle.infra.translation_clients import _format_numbered_prompt, _parse_numbered_response
from video_subtitle.infra.models import TranslationOptions

cfg = json.loads(Path("release/config.json").read_text(encoding="utf-8"))
p = cfg["llm"]["profiles"]["deepseek_flash"]

# 读取 SRT
SRT_PATH = Path(
    r"E:\研究数据\32\DVMM\DVMM-283 一般男女监控AV×魔镜便合作 "
    r"人妻在丈夫面前路上NTR 口套挑战后被寝取中出\DVMM-283_jp.srt"
)
SRT_RE = re.compile(
    r"(?P<index>\d+)\s*\n(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)
content = SRT_PATH.read_text(encoding="utf-8-sig")
texts = []
for m in SRT_RE.finditer(content.strip()):
    texts.append(re.sub(r"\s+", " ", m.group("text").strip()))

print(f"Total: {len(texts)} texts")

BATCH = 48
batch_texts = texts[:BATCH]
options = TranslationOptions(
    source_language="ja",
    target_language="zh",
    timeout_seconds=120,
    batch_size=BATCH,
    extra={"style": "natural_subtitle", "glossary": {}},
)

prompt = _format_numbered_prompt(batch_texts, options)
print(f"Prompt: {len(prompt)} chars, ~{len(prompt)//3} tokens est.")

SYSTEM_PROMPT = (
    "你是一位专业的影视/动画字幕翻译专家。你的任务是将外文字幕翻译成流畅自然的中文，"
    "严格保留原文的语气、情感、敬语层级和上下文连贯性。\n\n"
    "核心规则：\n"
    "1. 只输出译文，按条目顺序每行一条，禁止添加任何解释、备注、括号注释或元信息。\n"
    "2. 输出格式为 \"序号. 译文\"，如 \"1. 我明白了。\"，每条占一行。\n"
    "3. 译文应符合中文字幕阅读习惯：简短、口语化，每条不超过 20 个汉字。\n"
    "4. 不要合并或拆分条目——输入有几条就输出几条，每条的编号必须与输入一一对应。\n"
    "5. 不要输出任何 JSON、Markdown 代码块或其他格式包装。"
)

print("\nCalling DeepSeek with project prompt...")
t0 = time.monotonic()
resp = httpx.post(
    f"{p['base_url'].rstrip('/')}/chat/completions",
    headers={"Authorization": f"Bearer {p['api_key']}", "Content-Type": "application/json"},
    json={
        "model": p["model_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 8192,
    },
    timeout=180,
)
resp.raise_for_status()
data = resp.json()
resp_content = data["choices"][0]["message"]["content"]
tokens = data.get("usage", {}).get("total_tokens", "?")
finish_reason = data["choices"][0].get("finish_reason", "?")
elapsed = time.monotonic() - t0

translations = _parse_numbered_response(resp_content, BATCH)
print(f"Done! {elapsed:.1f}s, tokens: {tokens}, finish: {finish_reason}")
print(f"Parsed: {len(translations)}/{BATCH}")

# Show first/last few
for i in range(min(5, len(translations))):
    print(f"  [{i+1:>2}] {translations[i]}")
if len(translations) > 10:
    print("  ...")
    for i in range(len(translations) - 3, len(translations)):
        print(f"  [{i+1:>2}] {translations[i]}")
