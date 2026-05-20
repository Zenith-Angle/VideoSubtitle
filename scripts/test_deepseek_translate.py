"""独立测试 DeepSeek 字幕翻译 —— 脱离项目，纯 API 调用验证。"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx

# ── 配置（从 release/config.json 读取） ──
RELEASE_CONFIG = Path(__file__).resolve().parents[1] / "release" / "config.json"
config = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8"))
profile = config["llm"]["profiles"]["deepseek_flash"]
API_KEY = profile["api_key"]
BASE_URL = profile["base_url"].rstrip("/")
MODEL = profile["model_id"]
TIMEOUT = 120

SRT_PATH = Path(
    r"E:\研究数据\32\DVMM\DVMM-283 一般男女监控AV×魔镜便合作 "
    r"人妻在丈夫面前路上NTR 口套挑战后被寝取中出\DVMM-283_jp.srt"
)
OUTPUT_PATH = SRT_PATH.with_name(SRT_PATH.stem + "_zh.srt")

# ── SRT 解析 ──
SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n"
    r"(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)

SYSTEM_PROMPT = (
    "你是专业的日中字幕翻译专家。将日语字幕翻译成流畅自然的中文，"
    "严格保留原文的语气和情感。\n\n"
    "核心规则：\n"
    "1. 只输出译文，按条目顺序每行一条，格式为 \"序号. 译文\"\n"
    "2. 译文简短口语化，每行不超过 20 个汉字\n"
    "3. 保持角色名称一致性\n"
    "4. 敬语适当处理，不要逐字硬译\n"
    "5. 不要输出任何解释、备注或 Markdown 标记\n"
)


def parse_srt(path: Path) -> list[dict]:
    """解析 SRT 为 [{index, start, end, text}, ...]"""
    text = path.read_text(encoding="utf-8-sig")
    blocks = []
    for m in SRT_BLOCK_RE.finditer(text.strip()):
        blocks.append({
            "index": int(m.group("index")),
            "start": m.group("start"),
            "end": m.group("end"),
            "text": re.sub(r"\s+", " ", m.group("text").strip()),
        })
    if not blocks:
        raise ValueError("SRT 解析失败")
    print(f"解析到 {len(blocks)} 条字幕")
    return blocks


def translate_batch(texts: list[str], batch_idx: int, total_batches: int) -> list[str]:
    """调用 DeepSeek API 翻译一批文本。"""
    user_prompt = "请将以下日语字幕翻译为中文：\n"
    user_prompt += "严格按 \"序号. 译文\" 格式逐行输出。\n\n"
    for i, t in enumerate(texts, 1):
        user_prompt += f"{i}. {t}\n"
    user_prompt += "\n请输出译文："

    for attempt in range(3):
        try:
            resp = httpx.post(
                f"{BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 4096,
                },
                timeout=TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]

            # 解析编号行
            parsed = _parse_numbered(content, len(texts))
            if len(parsed) != len(texts):
                raise ValueError(
                    f"返回行数不匹配: 期望 {len(texts)}, 实际 {len(parsed)}"
                )
            print(
                f"  Batch {batch_idx}/{total_batches} OK "
                f"({len(texts)} 条, tokens: {data.get('usage', {}).get('total_tokens', '?')})"
            )
            return parsed
        except Exception as e:
            print(f"  Batch {batch_idx} 第{attempt+1}次失败: {e}")
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Batch {batch_idx} 三次重试均失败")


def _parse_numbered(content: str, expected: int) -> list[str]:
    """解析 LLM 返回的编号文本。"""
    lines = content.strip().splitlines()
    result: dict[int, str] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        for sep in (".", "、", " ", ")"):
            parts = line.split(sep, 1)
            if len(parts) == 2 and parts[0].strip().isdigit():
                idx = int(parts[0].strip())
                result[idx] = parts[1].strip()
                break
    if result:
        return [result.get(i, "") for i in range(1, expected + 1)]
    # 无编号 → 按行切分
    non_empty = [l for l in lines if l]
    if len(non_empty) == expected:
        return non_empty
    if len(non_empty) < expected:
        return non_empty + [""] * (expected - len(non_empty))
    return non_empty[:expected]


def write_srt(blocks: list[dict], translations: list[str], output: Path) -> None:
    """写入中文 SRT。"""
    parts = []
    for block, zh in zip(blocks, translations):
        parts.append(
            f"{block['index']}\n"
            f"{block['start']} --> {block['end']}\n"
            f"{zh}\n"
        )
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"已写入 {output}")


def main():
    # 只翻译前 30 条做验证
    LIMIT = 30
    BATCH_SIZE = 10

    blocks = parse_srt(SRT_PATH)[:LIMIT]
    texts = [b["text"] for b in blocks]

    # 分批
    batches = [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    all_translations: list[str] = []

    print(f"\n开始翻译 {len(texts)} 条字幕，共 {len(batches)} 批\n")
    t0 = time.monotonic()

    for bi, batch in enumerate(batches, 1):
        result = translate_batch(batch, bi, len(batches))
        all_translations.extend(result)

    elapsed = time.monotonic() - t0
    print(f"\n翻译完成！耗时 {elapsed:.1f} 秒")

    # 展示结果
    for b, zh in zip(blocks, all_translations):
        print(f"  [{b['index']:>3}] {b['text'][:35]:<35} → {zh}")

    # 写入完整 SRT（仅翻译的部分）
    write_srt(blocks, all_translations, OUTPUT_PATH)


if __name__ == "__main__":
    main()
