"""Lossless evidence units and subtitle layout, independent of provider calls."""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
from typing import Any, Iterable, Mapping

@dataclass(frozen=True, slots=True)
class DialogueUnit:
    id: int
    source_ids: tuple[int, ...]
    start_ms: int
    end_ms: int
    source: str
    uncertain: tuple[str, ...] = ()
    audio_recheck: str = ''

    def as_prompt_item(self):
        item = {'unit_id': self.id, 'source': self.source}
        if self.audio_recheck:
            item['audio_recheck_alternative'] = self.audio_recheck
        return item

    def evidence(self):
        return {'id': self.id, 'source_ids': list(self.source_ids), 'start_ms': self.start_ms,
                'end_ms': self.end_ms, 'text': self.source}


def reconstruct_dialogue_units(cues: Iterable[Mapping[str, Any]], *, max_duration_ms=12_000,
                               max_cues=8, joiner='', max_gap_ms=900):
    rows = list(cues)
    seen = set()
    for i, c in enumerate(rows):
        if type(c.get('id')) is not int or c['id'] <= 0 or c['id'] in seen:
            raise ValueError('原文编号无效或重复')
        seen.add(c['id'])
        if not isinstance(c.get('text'), str) or not c['text'].strip():
            raise ValueError('原文不能有空白片段')
        if any(type(c.get(k)) is not int for k in ('start_ms', 'end_ms')) or c['start_ms'] < 0 or c['end_ms'] <= c['start_ms']:
            raise ValueError('原文时间轴无效')
        if i and c['start_ms'] < rows[i-1]['end_ms']:
            raise ValueError('原文时间轴重叠，需先校正时间证据')
    result, group = [], []
    def flush():
        if group:
            result.append(DialogueUnit(len(result)+1, tuple(c['id'] for c in group), group[0]['start_ms'],
                                       group[-1]['end_ms'], joiner.join(c['text'] for c in group)))
            group.clear()
    for c in rows:
        if group:
            prev = group[-1]
            gap_ms = c['start_ms']-prev['end_ms']
            lexical_bridge = (
                gap_ms <= 6_000
                and any(
                    str(prev['text']).rstrip().endswith(left)
                    and str(c['text']).lstrip().startswith(right)
                    for left, right in (('好', 'き'), ('言', 'って'), ('思', 'って'))
                )
            )
            boundary = (not lexical_bridge and (gap_ms > max_gap_ms or len(group) >= max_cues
                        or c['end_ms']-group[0]['start_ms'] > max_duration_ms)
                        )
            if boundary:
                flush()
        group.append(c)
    flush()
    validate_unit_coverage(result, [c['id'] for c in rows])
    return result


def validate_unit_coverage(units, cue_ids):
    if [i for u in units for i in u.source_ids] != list(cue_ids):
        raise ValueError('话语单元没有无损覆盖原始 ASR cue')


def semantic_translation_prompt(units, *, source_language, target_language, document_brief=None,
                                before=(), after=(), glossary=None, drafts=None,
                                review_round=0):
    value = {'task': 'translate_dialogue_units', 'source_language': source_language,
             'target_language': target_language, 'document_brief': document_brief or {},
             'glossary': glossary or {}, 'context_before': list(before), 'context_after': list(after),
             'units': [u.as_prompt_item() for u in units],
             'output_contract': {'units': [{'unit_id': 'same input ID', 'text': 'complete translated dialogue',
                                           'uncertain': 'specific unresolved ambiguity or empty string'}]}}
    if drafts is not None:
        value['task'] = 'refine_dialogue_units' if review_round else 'adjudicate_dialogue_units'
        value['review_round'] = review_round
        value['drafts'] = drafts
        value['output_contract']['units'][0].update({
            'verdict': 'accept | revise | source_uncertain (classify the returned text)',
            'quality_score': 'integer 0..100 for the returned text',
            'problems': ['specific accuracy, fluency, style or terminology problem found in the supplied draft'],
        })
        value['review_contract'] = (
            'Act as the final native-language subtitle editor. Compare every draft against its source unit and '
            'surrounding context. Correct mistranslation, literal idioms, omitted or invented meaning, negation, '
            'speaker agency, subject/object, terminology, untranslated source text, dangling clauses and broken '
            'sentence boundaries. Rewrite fragment-shaped drafts into concise, complete, natural spoken subtitles '
            'when the surrounding evidence makes the meaning clear. If evidence is corrupt, keep only defensible '
            'meaning and describe the unresolved point in uncertain; never copy meaningless ASR fragments into the '
            'target subtitle. For Chinese output, uncertain names must use readable Chinese phonetic text or a neutral '
            'role, and wholly unintelligible speech may use an ellipsis; Japanese kana must never remain in target '
            'text. Preserve a good draft unchanged. A supplied quality_flags list is a defect to repair, '
            'not optional advice. Judge accuracy, fluency, style and terminology separately before editing. '
            'Problems must be short and specific. The verdict classifies the returned text after editing: accept '
            'means no material defect remains, revise means another focused pass is still useful, and '
            'source_uncertain means the evidence cannot support a more definite translation. Do not mark a clear '
            'translation as revise merely to make cosmetic changes. Return every supplied unit_id once.'
        )
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def parse_semantic_translation(raw, units, *, review=False):
    expected = {u.id for u in units}
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip())
    value = json.loads(text)
    rows = value.get('units') if isinstance(value, dict) else None
    if not isinstance(rows, list):
        raise ValueError('语义翻译响应缺少 units 数组')
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('语义翻译响应含无效 unit_id')
        raw_uid = row.get('unit_id')
        if type(raw_uid) is int:
            uid = raw_uid
        elif isinstance(raw_uid, str) and re.fullmatch(r'[1-9]\d*', raw_uid):
            uid = int(raw_uid)
        else:
            raise ValueError('语义翻译响应含无效 unit_id')
        if uid not in expected or uid in result:
            raise ValueError('语义翻译响应的 unit_id 不匹配或重复')
        if not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError(f'语义单元 {uid} 的译文为空')
        uncertain = row.get('uncertain', '')
        if not isinstance(uncertain, str):
            raise ValueError('uncertain 必须是字符串')
        translated = row['text'].strip()
        parsed = {'text': translated, 'uncertain': uncertain.strip()}
        if review:
            verdict = row.get('verdict')
            if verdict is None:
                verdict = ('source_uncertain' if parsed['uncertain'] else
                           ('revise' if chinese_fluency_flags(translated) else 'accept'))
            if verdict not in {'accept', 'revise', 'source_uncertain'}:
                raise ValueError('verdict 必须是 accept、revise 或 source_uncertain')
            if parsed['uncertain'] and verdict == 'accept':
                verdict = 'source_uncertain'
            score = row.get('quality_score')
            if score is None:
                score = {'accept': 95, 'revise': 70, 'source_uncertain': 60}[verdict]
            if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 100:
                raise ValueError('quality_score 必须是 0 到 100 的整数')
            problems = row.get('problems', [])
            if not isinstance(problems, list) or any(not isinstance(problem, str) for problem in problems):
                raise ValueError('problems 必须是字符串数组')
            parsed.update(verdict=verdict, quality_score=score,
                          problems=[problem.strip() for problem in problems if problem.strip()][:8])
        result[uid] = parsed
    if set(result) != expected:
        raise ValueError('语义翻译响应没有覆盖全部单元')
    return result


def chinese_fluency_flags(text: str) -> tuple[str, ...]:
    """Cheap gates for defects that a final Chinese subtitle must not publish silently."""
    flags = []
    normalized = re.sub(r'[。！？!?；;…]+$', '', text.strip())
    if normalized in {'嗯', '啊', '哦', '诶', '哎', '欸', '对', '好', '是', '不', '行', '喂'}:
        return ()
    if re.search(r'[\u3040-\u30ff]', text):
        flags.append('残留日语假名')
    if re.search(r'(?:^|[。！？!?；;])(?:被|把|从|向|给|跟|和|与|或|在|对|为|由|以)(?:别人|其他人|外国人|他人|人家)?[。！？!?；;]', text):
        flags.append('存在无谓语介词残句')
    if re.fullmatch(r'(?:的|了|着|过|吗|呢|啊|哦|嗯|吧|和|与|或|在|被|把|从|对|给|为)[。！？!?；;…]*', text.strip()):
        flags.append('片段没有独立语义')
    return tuple(flags)


def _subtitle_display_parts(text: str, max_line_chars: int = 16) -> list[str]:
    clauses = re.findall(r'.+?(?:[，。！？!?；;]|$)', text, re.S) or [text]
    lines = []
    closing = '，。！？!?；;：、）】》”’'
    for clause in clauses:
        remaining = clause
        while len(remaining) > max_line_chars:
            cut = max_line_chars
            while cut > 1 and remaining[cut] in closing:
                cut -= 1
            lines.append(remaining[:cut])
            remaining = remaining[cut:]
        if not remaining:
            continue
        if lines and len(lines[-1]) + len(remaining) <= max_line_chars:
            lines[-1] += remaining
        else:
            lines.append(remaining)
    return ['\n'.join(lines[index:index + 2]) for index in range(0, len(lines), 2)]


def lay_out_translations(cues, units, translations):
    """Display complete clauses, never proportionally cut Chinese characters.

    Source envelopes are authoritative. Intra-unit clause timing is estimated;
    the audit records it explicitly. Original ASR cues remain a separate file.
    """
    units = list(units)
    validate_unit_coverage(units, [c['id'] for c in cues])
    output = []
    for unit_index, unit in enumerate(units):
        text = translations[unit.id]['text'].strip()
        if not text:
            raise ValueError('布局不能用占位符替代空译文')
        parts = _subtitle_display_parts(text)
        next_start = units[unit_index + 1].start_ms if unit_index + 1 < len(units) else unit.end_ms
        required_end = unit.start_ms + round(len(text) / 9 * 1000)
        display_end = max(unit.end_ms, min(next_start, required_end))
        duration = display_end-unit.start_ms
        cursor, used, total = unit.start_ms, 0, sum(len(t.replace('\n', '')) for t in parts)
        for idx, part in enumerate(parts):
            used += len(part.replace('\n', ''))
            end = display_end if idx == len(parts)-1 else unit.start_ms+round(duration*used/total)
            if end <= cursor:
                raise ValueError('话语过短，无法在证据时间内布局')
            output.append({'id': len(output)+1, 'start_ms': cursor, 'end_ms': end,
                           'text': part, 'source_ids': list(unit.source_ids), 'unit_id': unit.id,
                           'timing': 'source_envelope' if len(parts)==1 else 'estimated_clause',
                           'reading_cps': round(len(part)/(end-cursor)*1000, 2)})
            cursor = end
    return output
