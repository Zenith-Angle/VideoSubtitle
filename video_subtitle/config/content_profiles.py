from __future__ import annotations

from typing import Literal


ContentProfile = Literal["general", "jav"]
CONTENT_PROFILES = {"general", "jav"}

JAV_CORRECTION_INSTRUCTIONS = (
    "Domain context: this is Japanese adult-video dialogue involving adults. Use that context only to "
    "disambiguate ASR evidence. Preserve explicit sexual vocabulary, body-part terms, moans, onomatopoeia, "
    "commands, refusals, disgust, negation, speaker agency, and who acts on whom. Do not censor, euphemize, "
    "romanticize, or invent dialogue, relationships, consent, names, or acts that the supplied ASR evidence "
    "does not support."
)

JAV_TRANSLATION_INSTRUCTIONS = (
    "JAV 成人内容翻译规则（出场者均为成年人）：忠实保留露骨性用语、身体部位、喘息和拟声词、命令、"
    "拒绝、厌恶、否定语义、说话者主观意愿以及动作的施受关系；不得审查、淡化、委婉化、美化或擅自"
    "补写。只依据原字幕和紧邻上下文消歧，不臆测人物关系、同意状态、姓名或原文没有表达的行为。"
    "译文应是自然、简洁、口语化的简体中文字幕。"
)


def normalize_content_profile(value: object, *, default: ContentProfile = "general") -> ContentProfile:
    profile = str(value or "").strip().lower()
    return profile if profile in CONTENT_PROFILES else default


def translation_instructions(profile: object) -> str:
    return JAV_TRANSLATION_INSTRUCTIONS if normalize_content_profile(profile) == "jav" else ""


def correction_instructions(profile: object) -> str:
    return JAV_CORRECTION_INSTRUCTIONS if normalize_content_profile(profile) == "jav" else ""
