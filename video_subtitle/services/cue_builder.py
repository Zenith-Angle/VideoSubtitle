"""Deterministic sentence boundaries and display layout from timed evidence.

Translation works on speech units; line wrapping happens only after translation.
Text is never corrected, shortened, or invented to satisfy display metrics.
"""
from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Sequence

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.models import AsrTranscript

_END = re.compile(r'[。！？!?](?:[」』"\u201d]*)$')


class CueBuilder:
    def __init__(self, *, pause_seconds: float = 1.5, max_unit_seconds: float = 20,
                 max_unit_chars: int = 180, line_chars: int = 22):
        self.pause_seconds = pause_seconds
        self.max_unit_seconds = max_unit_seconds
        self.max_unit_chars = max_unit_chars
        self.line_chars = max(8, min(80, int(line_chars)))

    def from_transcript(self, transcript: AsrTranscript) -> list[SubtitleSegment]:
        atoms: list[SubtitleSegment] = []
        for source_id, segment in enumerate(transcript.segments, 1):
            words = segment.words
            # A provider without word timings keeps its actual segment window.
            if not words:
                atoms.append(SubtitleSegment(len(atoms) + 1, segment.start, segment.end,
                                             segment.text, transcript.language or "auto", source_ids=(source_id,)))
                continue
            prefix = ""
            for word in words:
                start, end = word.get("start"), word.get("end")
                text = word.get("word")
                if (not isinstance(text, str) or not text or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end))):
                    raise ValueError("ASR 词时间证据无效")
                # Zero-duration tokens are punctuation, not separate subtitle cues.
                start, end = max(segment.start, start), min(segment.end, end)
                if atoms and end <= start and atoms[-1].source_ids == (source_id,):
                    atoms[-1] = replace(atoms[-1], text=atoms[-1].text + text)
                elif end > start:
                    atoms.append(SubtitleSegment(len(atoms) + 1, start, end, prefix + text,
                                                 transcript.language or "auto", source_ids=(source_id,),
                                                 timing_spans=((start, end),)))
                    prefix = ""
                else:
                    prefix += text
            if prefix:
                atoms.append(SubtitleSegment(len(atoms) + 1, segment.start, segment.end, prefix,
                    transcript.language or "auto", source_ids=(source_id,)))
        return self._group(atoms, word_atoms=True)

    def from_subtitles(self, segments: Sequence[SubtitleSegment]) -> list[SubtitleSegment]:
        # User SRT boundaries are authoritative, including overlaps/multiple speakers.
        return [replace(s, index=i) for i, s in enumerate(segments, 1)]

    def _group(self, atoms: Sequence[SubtitleSegment], *, word_atoms: bool) -> list[SubtitleSegment]:
        result: list[SubtitleSegment] = []
        pending: list[SubtitleSegment] = []
        def flush():
            if pending:
                text = "".join(s.text for s in pending).strip()
                if text:
                    result.append(SubtitleSegment(len(result) + 1, pending[0].start,
                        max(s.end for s in pending), text, pending[0].language,
                        source_ids=tuple(dict.fromkeys(n for s in pending for n in s.source_ids)),
                        timing_spans=tuple(span for s in pending for span in s.timing_spans)))
                pending.clear()
        for atom in atoms:
            if pending and (atom.start - pending[-1].end >= self.pause_seconds
                            or atom.end - pending[0].start > self.max_unit_seconds
                            or sum(len(s.text) for s in pending) + len(atom.text) > self.max_unit_chars):
                flush()
            pending.append(atom)
            if _END.search(atom.text.strip()) or not word_atoms:
                flush()
        flush()
        return result

    def wrap(self, text: str) -> str:
        text = " ".join(text.split())
        lines = []
        while len(text) > self.line_chars:
            window = text[:self.line_chars]
            choices = [m.end() for m in re.finditer(r'[，,。！？!?；;、]|\s+', window)]
            minimum = max(self.line_chars // 2, len(text) - self.line_chars) if len(text) <= self.line_chars * 2 else self.line_chars // 2
            cut = next((p for p in reversed(choices) if p >= minimum), self.line_chars)
            lines.append(text[:cut].strip())
            text = text[cut:].lstrip()
        if text:
            lines.append(text)
        return "\n".join(lines)

    def display(self, units: Sequence[SubtitleSegment], *, translated: bool = False) -> list[SubtitleSegment]:
        result = []
        for unit in units:
            text = " ".join((unit.translation if translated else unit.text).split())
            spans = unit.timing_spans
            pieces = []
            remaining = text
            # Translation units may span a complete sentence. Display pages
            # divide that translation at punctuation and actual word boundaries.
            while translated and len(spans) > 1 and len(remaining) > self.line_chars * 2:
                window = remaining[:self.line_chars * 2]
                cuts = [m.end() for m in re.finditer(r'[，,。！？!?；;、]|\s+', window)]
                cut = next((p for p in reversed(cuts) if p >= self.line_chars), self.line_chars * 2)
                pieces.append(remaining[:cut].strip())
                remaining = remaining[cut:].lstrip()
            pieces.append(remaining)
            # There cannot be more pages than real timed words; a provider with
            # no word timings retains the source window and reports long lines.
            while len(pieces) > max(1, len(spans)):
                pieces[-2:] = [pieces[-2] + pieces[-1]]
            boundaries = [0]
            consumed = 0
            for i, piece in enumerate(pieces[:-1], 1):
                consumed += len(piece)
                boundary = round(consumed / max(1, len(text)) * len(spans))
                boundaries.append(max(boundaries[-1] + 1, min(boundary, len(spans) - len(pieces) + i)))
            boundaries.append(len(spans))
            for i, piece in enumerate(pieces):
                start = unit.start if i == 0 else spans[boundaries[i]][0]
                end = unit.end if i == len(pieces) - 1 else spans[boundaries[i + 1] - 1][1]
                result.append(replace(unit, index=len(result) + 1, start=start, end=end,
                                      text=self.wrap(piece), translation=""))
        if translated:
            merged = []
            for cue in result:
                if (merged and cue.timing_spans and cue.end - cue.start < .25
                    and cue.source_ids == merged[-1].source_ids and 0 <= cue.start - merged[-1].end <= .1
                    and len(cue.text.replace("\n", "")) + len(merged[-1].text.replace("\n", "")) <= self.line_chars * 2):
                    previous = merged[-1]
                    a, b = previous.text.replace("\n", ""), cue.text.replace("\n", "")
                    joiner = " " if re.search(r'[A-Za-z0-9]$', a) and re.match(r'[A-Za-z0-9]', b) else ""
                    merged[-1] = replace(previous, end=cue.end, text=self.wrap(a + joiner + b))
                else:
                    merged.append(cue)
            result = [replace(s, index=i) for i, s in enumerate(merged, 1)]
            # A brief utterance may remain on screen briefly after speech ends,
            # but only inside the next cue's free interval (never shift onset).
            for i, cue in enumerate(result):
                if not cue.timing_spans:
                    continue
                next_start = result[i + 1].start if i + 1 < len(result) else cue.end
                desired = max(.6, len(re.sub(r'\s', '', cue.text)) / 12)
                end = min(max(cue.end, cue.start + desired), cue.end + 1, next_start)
                result[i] = replace(cue, end=max(cue.end, end))
        return result

    def report(self, cues: Sequence[SubtitleSegment]) -> dict:
        return {"cue_count": len(cues), "overlaps": sum(a.end > b.start for a, b in zip(cues, cues[1:])),
                "over_two_lines": sum(s.text.count("\n") >= 2 for s in cues),
                "fast_reading": sum(len(re.sub(r'\s', '', s.text)) / (s.end - s.start) > 12 for s in cues)}
