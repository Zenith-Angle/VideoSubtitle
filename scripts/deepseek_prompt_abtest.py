"""DeepSeek 字幕翻译 prompt A/B 测试脚本。

读取 release/config.json 中的 deepseek_flash 配置，对整份 SRT 进行多方案
完整翻译，并输出每个方案的译文 SRT 与质量统计。脚本不打印 API Key。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
RELEASE_CONFIG = ROOT / "release" / "config.json"

SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n"
    r"(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)


@dataclass(slots=True)
class SrtBlock:
    index: int
    start: str
    end: str
    text: str


@dataclass(slots=True)
class Candidate:
    key: str
    name: str
    system_prompt: str
    user_instructions: list[str]
    temperature: float = 0.2


BASELINE_PROMPT = (
    "你是一位专业的影视/动画字幕翻译专家。你的任务是将外文字幕翻译成流畅自然的中文，"
    "严格保留原文的语气、情感、敬语层级和上下文连贯性。\n\n"
    "核心规则：\n"
    "1. 只输出译文，按条目顺序每行一条，禁止添加任何解释、备注、括号注释或元信息。\n"
    "2. 输出格式为 \"序号. 译文\"，如 \"1. 我明白了。\"，每条占一行。\n"
    "3. 如果某些条目是广告、片头片尾、画面描述文字等非对白内容，仍需翻译，不要跳过。\n"
    "4. 译文应符合中文字幕阅读习惯：简短、口语化，每条不超过 20 个汉字。\n"
    "5. 保持角色名称的音译一致性（同一角色名在全片中译名应相同）。\n"
    "6. 遇到敬语（さん/様/先生 等）应根据场景恰当处理，不要逐字硬译。\n"
    "7. 遇到拟声词、感叹词时，使用常见中文对应表达。\n"
    "8. 不要合并或拆分条目——输入有几条就输出几条，每条的编号必须与输入一一对应。\n"
    "9. 如果某条翻译后有歧义，选择最符合上下文的理解，不要标注多种可能。\n"
    "10. 不要输出任何 JSON、Markdown 代码块或其他格式包装。"
)


NATURAL_PROMPT = (
    "你是资深日中影视字幕译者，专门处理成人向剧情对白、采访式对白和生活口语。"
    "目标是译出自然、顺口、像真人中文字幕的简体中文，而不是逐字解释日语。\n\n"
    "翻译原则：\n"
    "1. 每条只输出一行中文译文，必须按输入编号输出，格式为 \"序号. 译文\"。\n"
    "2. 保留人物语气、亲密程度、羞耻、犹豫、撒娇、命令、兴奋等情绪；不要把口语翻成书面腔。\n"
    "3. 日语省略主语时，中文也优先自然省略；除非理解会混乱，不要机械补主语。\n"
    "4. 敬语、称呼和语气词按中文字幕习惯转写；さん/ちゃん/様 不要死板直译。\n"
    "5. 拟声词、喘息、停顿、重复表达要自然处理，可以译为常见中文口语或保留语气，不要解释。\n"
    "6. 成人内容按原意准确翻译，不回避、不净化、不额外发挥；粗俗程度与原文一致。\n"
    "7. 短句优先短译，长句可压缩到便于阅读；不要为了 20 字限制牺牲意思。\n"
    "8. 不要输出括号注释、解释、Markdown、JSON 或时间轴。"
)


CONTEXT_PROMPT = (
    "你是专业日中字幕翻译与校对。请在保持逐条对应的前提下，利用上下文保证整段字幕译名、"
    "称呼、情绪推进和代词指向一致。输出应像成片中文字幕，简洁、自然、准确。\n\n"
    "硬性规则：\n"
    "1. 输出条数必须与输入条数完全一致；编号必须从 1 连续到本批最后一条。\n"
    "2. 每行格式必须是 \"序号. 中文译文\"，不允许合并、拆分、漏译或增加说明。\n"
    "3. 参考上下文只用于理解，不要翻译上下文参考区里的内容，除非它也出现在待翻译条目中。\n"
    "4. 对人物关系、敬语、羞耻/挑逗/命令/拒绝等语气保持一致，不要弱化语气。\n"
    "5. 对重复短句、语气词、呻吟、停顿，用中文自然表达；不要机械保留日语词序。\n"
    "6. 对成人场景用词准确但不过度文学化；保持原文粗细程度，不自行审查。\n"
    "7. 只输出译文列表，不输出任何其他内容。"
)


FILM_HYBRID_PROMPT = (
    "你是资深日中影视字幕译者和成片字幕校对，正在翻译一整部影片的日语 SRT 字幕。"
    "请把每条字幕当作同一部影片中的连续对白处理，优先保证整片人物称呼、语气推进、"
    "成人场景用词和前后指代一致。\n\n"
    "翻译目标：\n"
    "1. 输出自然、顺口、像真实中文字幕的简体中文，不写成日语逐字解释。\n"
    "2. 成人内容必须按原意准确翻译，不回避、不净化、不额外发挥；粗俗程度与原文一致。\n"
    "3. 保留人物情绪：犹豫、羞耻、撒娇、命令、兴奋、拒绝、疼痛、喘息和停顿都要自然体现。\n"
    "4. 对片名、演员名、角色称呼、反复出现的词保持一致；不确定的专有词优先保守音译或直译，"
    "不要凭空改成另一种含义。\n"
    "5. 日语省略主语时，中文也优先自然省略；只有影响理解时才补出主语。\n"
    "6. 拟声词、语气词、重复短句按中文字幕习惯处理，可以压缩，但不能漏掉关键含义。\n\n"
    "硬性格式：\n"
    "1. 输入几条就必须输出几条，不能合并、拆分、跳过或新增条目。\n"
    "2. 每行必须是 \"序号. 中文译文\"，序号从 1 连续到本批最后一条。\n"
    "3. 只输出译文列表；不要输出解释、括号注释、Markdown、JSON、时间轴或原文。\n"
    "4. 译文中不得残留日文假名；确需保留名称时使用中文常见译名、汉字或音译。"
)


FILM_CONSERVATIVE_PROMPT = (
    "你是资深日中影视字幕译者和成片字幕校对，正在翻译一整部影片的日语 SRT 字幕。"
    "请把每条字幕当作同一部影片中的连续对白处理，利用全片上下文保持人物关系、称呼、"
    "语气推进和术语一致，但不得用全局猜测覆盖当前字幕的字面证据。\n\n"
    "翻译目标：\n"
    "1. 输出自然、顺口、像真实中文字幕的简体中文，不写成日语逐字解释。\n"
    "2. 成人内容必须按原意准确翻译，不回避、不净化、不额外发挥；粗俗程度与原文一致。\n"
    "3. 保留人物情绪：犹豫、羞耻、撒娇、命令、兴奋、拒绝、疼痛、喘息和停顿都要自然体现。\n"
    "4. 片名、演员名、角色称呼和反复出现的词要一致，但遇到当前字幕明确出现的人名、称呼或专有词时，"
    "必须按当前原文翻译，不能因为片名或上下文把它替换成另一个人。\n"
    "5. 不确定的专有词优先保守音译、直译或按行业常用含义处理；不要凭空改写成另一种含义。\n"
    "6. 日语省略主语时，中文也优先自然省略；只有影响理解时才补出主语。\n"
    "7. 拟声词、语气词、重复短句按中文字幕习惯处理，可以压缩，但不能漏掉关键含义。\n\n"
    "硬性格式：\n"
    "1. 输入几条就必须输出几条，不能合并、拆分、跳过或新增条目。\n"
    "2. 每行必须是 \"序号. 中文译文\"，序号从 1 连续到本批最后一条。\n"
    "3. 只输出译文列表；不要输出解释、括号注释、Markdown、JSON、时间轴或原文。\n"
    "4. 译文中不得残留日文假名；确需保留名称时使用中文常见译名、汉字或音译。"
)


FILM_FINAL_PROMPT = (
    "你是资深日中影视字幕译者和成片字幕校对，正在翻译一整部影片的日语 SRT 字幕。"
    "请把每条字幕当作同一部影片中的连续对白处理，利用全片上下文保持人物关系、称呼、"
    "语气推进、成人场景术语和前后指代一致。\n\n"
    "翻译目标：\n"
    "1. 输出自然、顺口、像真实中文字幕的简体中文，不写成日语逐字解释。\n"
    "2. 成人内容必须按原意准确翻译，不回避、不净化、不额外发挥；粗俗程度与原文一致。\n"
    "3. 保留人物情绪：犹豫、羞耻、撒娇、命令、兴奋、拒绝、疼痛、喘息和停顿都要自然体现。\n"
    "4. 全片反复出现的称呼、演员名、角色关系和成人术语要保持一致。\n"
    "5. 字幕可能来自 ASR/OCR，存在同音误写或乱码；如果上下文证据充分，可以修正为更合理的中文，"
    "例如多人成人场景中的“林間/リンカン”通常不要译成森林或野外，而应按“轮奸/乱交/多人场景”理解。\n"
    "6. 但不要凭空改写当前字幕：当前条目明确出现的人名、称呼、专有词优先；只有明显是 ASR/OCR 错误时才按语境修正。\n"
    "7. 日语省略主语时，中文也优先自然省略；只有影响理解时才补出主语。\n"
    "8. 拟声词、语气词、重复短句按中文字幕习惯处理，可以压缩，但不能漏掉关键含义。\n\n"
    "硬性格式：\n"
    "1. 输入几条就必须输出几条，不能合并、拆分、跳过或新增条目。\n"
    "2. 每行必须是 \"序号. 中文译文\"，序号从 1 连续到本批最后一条。\n"
    "3. 只输出译文列表；不要输出解释、括号注释、Markdown、JSON、时间轴或原文。\n"
    "4. 译文中不得残留日文假名；确需保留名称时使用中文常见译名、汉字或音译。"
)


CANDIDATES = [
    Candidate(
        key="baseline",
        name="当前内置 prompt",
        system_prompt=BASELINE_PROMPT,
        user_instructions=[
            "请将以下日语字幕翻译为简体中文。",
            "严格按 \"序号. 译文\" 格式逐行输出。",
        ],
    ),
    Candidate(
        key="natural",
        name="口语自然字幕 prompt",
        system_prompt=NATURAL_PROMPT,
        user_instructions=[
            "请将以下日语字幕翻译成自然流畅的简体中文字幕。",
            "不要解释，不要加括号注释，不要输出时间轴。",
            "严格按 \"序号. 译文\" 格式逐行输出。",
        ],
    ),
    Candidate(
        key="contextual",
        name="上下文一致性 prompt",
        system_prompt=CONTEXT_PROMPT,
        user_instructions=[
            "请翻译“待翻译条目”中的日语字幕为简体中文。",
            "前文参考只用于理解语境，不要单独输出。",
            "严格按 \"序号. 译文\" 格式逐行输出。",
        ],
    ),
    Candidate(
        key="film_hybrid",
        name="整片语境 hybrid prompt",
        system_prompt=FILM_HYBRID_PROMPT,
        user_instructions=[
            "请将“待翻译条目”作为同一部影片中的连续 SRT 字幕翻译为简体中文。",
            "如果提供上下文参考，只用于理解人物关系、称呼和语气，不要单独输出参考区内容。",
            "严格逐条对应，按 \"序号. 译文\" 输出，禁止残留日文假名。",
        ],
        temperature=0.15,
    ),
    Candidate(
        key="film_conservative",
        name="整片语境保守 prompt",
        system_prompt=FILM_CONSERVATIVE_PROMPT,
        user_instructions=[
            "请将“待翻译条目”作为同一部影片中的连续 SRT 字幕翻译为简体中文。",
            "可以利用全片上下文保持一致，但当前条目的人名、称呼、专有词优先于全局猜测。",
            "严格逐条对应，按 \"序号. 译文\" 输出，禁止残留日文假名。",
        ],
        temperature=0.12,
    ),
    Candidate(
        key="film_final",
        name="整片语境最终候选 prompt",
        system_prompt=FILM_FINAL_PROMPT,
        user_instructions=[
            "请将“待翻译条目”作为同一部影片中的连续 SRT 字幕翻译为简体中文。",
            "利用整片语境处理称呼、术语、ASR/OCR 同音误写和成人场景表达，但不要无证据改写。",
            "严格逐条对应，按 \"序号. 译文\" 输出，禁止残留日文假名。",
        ],
        temperature=0.12,
    ),
]


def parse_srt(path: Path) -> list[SrtBlock]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks: list[SrtBlock] = []
    for match in SRT_BLOCK_RE.finditer(text.strip()):
        blocks.append(
            SrtBlock(
                index=int(match.group("index")),
                start=match.group("start"),
                end=match.group("end"),
                text=re.sub(r"\s+", " ", match.group("text").strip()),
            )
        )
    if not blocks:
        raise ValueError(f"SRT 解析失败: {path}")
    return blocks


def load_deepseek_profile() -> dict[str, str]:
    cfg = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8-sig"))
    profile = cfg["llm"]["profiles"]["deepseek_flash"]
    if not profile.get("api_key"):
        raise RuntimeError("release/config.json 中 deepseek_flash 缺少 api_key")
    return {
        "api_key": profile["api_key"],
        "base_url": profile["base_url"].rstrip("/"),
        "model": profile["model_id"],
    }


def build_user_prompt(
    batch: list[SrtBlock],
    candidate: Candidate,
    before_context: list[SrtBlock],
    after_context: list[SrtBlock],
) -> str:
    parts = list(candidate.user_instructions)
    if before_context or after_context:
        parts.append("\n上下文参考：")
        for item in before_context:
            parts.append(f"  前文 {item.index}. {item.text}")
        for item in after_context:
            parts.append(f"  后文 {item.index}. {item.text}")
    parts.append("\n待翻译条目：")
    for i, item in enumerate(batch, start=1):
        parts.append(f"  {i}. {item.text}")
    parts.append("\n请输出译文：")
    return "\n".join(parts)


def parse_numbered(content: str, expected: int) -> list[str]:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    result: dict[int, str] = {}
    for line in lines:
        match = re.match(r"^\s*(\d+)[\.\、\)\s：:]\s*(.+?)\s*$", line)
        if match:
            result[int(match.group(1))] = match.group(2).strip()
    if result:
        return [result.get(index, "") for index in range(1, expected + 1)]
    if len(lines) == expected:
        return lines
    if len(lines) > expected:
        return lines[:expected]
    return lines + [""] * (expected - len(lines))


def quality_stats(blocks: list[SrtBlock], translations: list[str]) -> dict[str, Any]:
    empty = sum(1 for item in translations if not item.strip())
    numbered_leak = sum(1 for item in translations if re.search(r"(?m)^\s*\d+\.\s+", item))
    timeline_leak = sum(1 for item in translations if "-->" in item)
    japanese_left = sum(1 for item in translations if re.search(r"[\u3040-\u30ff]", item))
    too_long = sum(1 for item in translations if len(item.strip()) > 32)
    avg_len = round(sum(len(item.strip()) for item in translations) / max(1, len(translations)), 2)
    return {
        "items": len(blocks),
        "empty": empty,
        "numbered_leak": numbered_leak,
        "timeline_leak": timeline_leak,
        "japanese_left": japanese_left,
        "too_long_over_32": too_long,
        "avg_len": avg_len,
    }


def call_deepseek(
    client: httpx.Client,
    profile: dict[str, str],
    candidate: Candidate,
    prompt: str,
    batch_no: int,
    total_batches: int,
    expected: int,
) -> tuple[list[str], dict[str, Any]]:
    payload = {
        "model": profile["model"],
        "messages": [
            {"role": "system", "content": candidate.system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": candidate.temperature,
        "max_tokens": max(512, expected * 96 + 300),
        "stream": False,
    }
    for attempt in range(1, 4):
        response = client.post(
            f"{profile['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {profile['api_key']}"},
            json=payload,
            timeout=180,
        )
        try:
            response.raise_for_status()
            data = response.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            translations = parse_numbered(content, expected)
            if len(translations) == expected and all(item.strip() for item in translations):
                usage = data.get("usage", {})
                print(
                    f"[{candidate.key}] batch {batch_no}/{total_batches} OK "
                    f"items={expected} tokens={usage.get('total_tokens', '?')}"
                )
                return translations, {
                    "usage": usage,
                    "finish_reason": data.get("choices", [{}])[0].get("finish_reason"),
                }
            raise ValueError(f"返回条数或空译文异常: {len(translations)}/{expected}")
        except Exception as exc:
            print(f"[{candidate.key}] batch {batch_no}/{total_batches} attempt {attempt} failed: {exc}")
            if attempt == 3:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def write_srt(blocks: list[SrtBlock], translations: list[str], output: Path) -> None:
    parts = [
        f"{block.index}\n{block.start} --> {block.end}\n{translation.strip()}\n"
        for block, translation in zip(blocks, translations)
    ]
    output.write_text("\n".join(parts), encoding="utf-8")


def run_candidate(
    client: httpx.Client,
    profile: dict[str, str],
    blocks: list[SrtBlock],
    candidate: Candidate,
    output_dir: Path,
    batch_size: int,
    context_before: int,
    context_after: int,
) -> dict[str, Any]:
    translations: list[str] = []
    usage_total: dict[str, int] = {}
    if batch_size <= 0:
        batches = [blocks]
    else:
        batches = [blocks[i : i + batch_size] for i in range(0, len(blocks), batch_size)]
    t0 = time.monotonic()
    for batch_index, batch in enumerate(batches, start=1):
        start = 0 if batch_size <= 0 else (batch_index - 1) * batch_size
        before = blocks[max(0, start - context_before) : start]
        after = blocks[start + len(batch) : start + len(batch) + context_after]
        prompt = build_user_prompt(batch, candidate, before, after)
        translated, meta = call_deepseek(
            client,
            profile,
            candidate,
            prompt,
            batch_index,
            len(batches),
            len(batch),
        )
        translations.extend(translated)
        for key, value in (meta.get("usage") or {}).items():
            if isinstance(value, int):
                usage_total[key] = usage_total.get(key, 0) + value
    elapsed = round(time.monotonic() - t0, 2)
    output_path = output_dir / f"{candidate.key}_zh.srt"
    write_srt(blocks, translations, output_path)
    stats = quality_stats(blocks, translations)
    return {
        "key": candidate.key,
        "name": candidate.name,
        "output": str(output_path),
        "elapsed_seconds": elapsed,
        "usage": usage_total,
        "stats": stats,
        "samples": [
            {
                "index": blocks[i].index,
                "source": blocks[i].text,
                "translation": translations[i],
            }
            for i in [0, min(20, len(blocks) - 1), min(80, len(blocks) - 1), len(blocks) - 1]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("srt", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "cache" / "prompt_abtest")
    parser.add_argument("--batch-size", type=int, default=96, help="每批条数；0 或负数表示整份字幕一次请求")
    parser.add_argument("--context-before", type=int, default=3)
    parser.add_argument("--context-after", type=int, default=1)
    parser.add_argument("--candidates", default="baseline,natural,contextual")
    args = parser.parse_args()

    blocks = parse_srt(args.srt)
    profile = load_deepseek_profile()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = {item.strip() for item in args.candidates.split(",") if item.strip()}
    candidates = [item for item in CANDIDATES if item.key in selected]
    if not candidates:
        raise ValueError("没有选中的候选方案")

    print(f"SRT: {args.srt}")
    print(f"字幕条数: {len(blocks)}")
    print(f"模型: {profile['model']} @ {profile['base_url']}")
    print(f"候选方案: {', '.join(item.key for item in candidates)}")

    report: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for candidate in candidates:
            print(f"\n=== Running {candidate.key}: {candidate.name} ===")
            report.append(
                run_candidate(
                    client,
                    profile,
                    blocks,
                    candidate,
                    args.output_dir,
                    args.batch_size,
                    args.context_before,
                    args.context_after,
                )
            )

    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告: {report_path}")
    for item in report:
        print(json.dumps({
            "key": item["key"],
            "elapsed_seconds": item["elapsed_seconds"],
            "usage": item["usage"],
            "stats": item["stats"],
            "output": item["output"],
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
