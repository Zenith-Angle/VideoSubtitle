"""Bounded subtitle agent: observe durable cues, choose work, act, validate, commit.

Models can propose translation edits and local audio checks. The host owns IDs,
timing, budgets, progress and publication. A bad cue never discards good cues.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from video_subtitle.infra.completion_clients import CompletionResponse, CompletionValidationError, CompletionRetryableError
from video_subtitle.infra.errors import AgentNeedsAttention, ProviderUnavailableError, TranslationInterrupted
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedStageResult, _TranslationChunk, document_json, parse_document,
)
from video_subtitle.services.semantic_workflow import reconstruct_dialogue_units
from video_subtitle.utils.file_utils import atomic_write_text


def quality_issue(text, language, allowed_terms=()):
    residual = text
    for term in allowed_terms:
        if term:
            residual = residual.replace(term, '')
    if language.lower() in {'zh', 'zh-cn', 'zh-hans'} and re.search(r'[ぁ-ゖァ-ヺ]', residual):
        return '译文仍含未翻译假名'
    if re.search(r'\[(?:听不清|待确认|待翻译)\]|^\s*(?:TODO|待翻译)\s*$', text, re.I):
        return '译文含占位内容'
    return ''


class SubtitleAgent:
    repair_rounds = 2

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def run(self, source_document, *, content_profile, glossary=None, target_language='zh',
            source_stage='source', checkpoint_dir=None, check_interrupt=None,
            on_chunk_complete=None, on_activity=None, recheck_audio=None, on_agent_update=None):
        p = self.pipeline
        document, _ = parse_document(dict(source_document), language=target_language, schema_version=p.config.schema_version)
        cues = document['cues']
        terms = dict(glossary or {})
        system = p._chunk_system_prompt(content_profile)
        identity = json.dumps(['subtitle-agent-v1', document, p.cache_identity, system,
                               terms, target_language, p.quality_review], ensure_ascii=False, sort_keys=True)
        path = None
        if checkpoint_dir is not None:
            path = Path(checkpoint_dir) / ('agent-' + hashlib.sha256(identity.encode()).hexdigest()) / 'state.json'
        entries = {c['id']: {'source': c, 'text': '', 'state': 'pending', 'issue': '',
                              'provider': '', 'model': '', 'audio_checked': False} for c in cues}
        events = []
        previous_requests = 0
        if path and path.is_file():
            try:
                saved = json.loads(path.read_text(encoding='utf-8'))
                if saved['identity'] == hashlib.sha256(identity.encode()).hexdigest():
                    events = saved.get('events', [])[-40:]
                    previous_requests = int(saved.get('summary', {}).get('requests_total') or 0)
                    p.review_changes = saved.get('review_changes', [])
                    p.edited_cue_ids = {change['id'] for change in p.review_changes}
                    for entry in saved['entries']:
                        original = entries.get(entry['source']['id'])
                        if original and entry['source'] == original['source'] and all(isinstance(entry.get(key), str) for key in ('text', 'provider', 'model', 'issue')):
                            state = entry.get('state')
                            if state in {'pending', 'draft', 'ready'}:
                                entries[entry['source']['id']] = entry
                                if quality_issue(entry['text'], target_language, terms.values()) or not entry['text']:
                                    entry['state'] = 'pending'
            except (OSError, ValueError, KeyError, TypeError):
                p.warnings.append('Agent 检查点损坏，已保留旧文件并重新处理。')
        calls_before = len(p._successful_calls)
        failed_calls = 0
        failed_attempts = []
        service_blocked = False
        provider_retries = 0
        consecutive_invalid = 0
        budget_exhausted = False

        def interrupt():
            if check_interrupt:
                check_interrupt()

        def summary(action='working', message=''):
            ready = sum(e['state'] == 'ready' for e in entries.values())
            return {'schema': 'subtitle-agent-v1', 'action': action, 'total': len(cues), 'ready': ready,
                    'draft': sum(e['state'] == 'draft' for e in entries.values()),
                    'pending': sum(e['state'] == 'pending' for e in entries.values()),
                    'unresolved_ids': [i for i, e in entries.items() if e['state'] != 'ready'],
                    'state_path': str(path) if path else None, 'message': message,
                    'requests_this_run': len(p._successful_calls) - calls_before + failed_calls,
                    'requests_total': previous_requests + len(p._successful_calls) - calls_before + failed_calls,
                    'events': events[-12:]}

        def save(action, message):
            events.append({'action': action, 'message': message})
            del events[:-40]
            current = summary(action, message)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(path, json.dumps({'identity': hashlib.sha256(identity.encode()).hexdigest(),
                    'target_language': target_language, 'allowed_terms': list(terms.values()),
                    'review_changes': p.review_changes,
                    'entries': list(entries.values()), 'events': events, 'summary': current}, ensure_ascii=False))
            p.agent_summary = current
            if on_agent_update:
                on_agent_update(current)
            if on_activity:
                on_activity(message)
            if on_chunk_complete:
                on_chunk_complete(current['ready'], len(cues))

        def failure(exc):
            nonlocal failed_calls, service_blocked, consecutive_invalid, budget_exhausted
            failed_calls += 1
            attempts = getattr(p.completion_client, 'last_attempts', [])
            failed_attempts.extend({'profile_id': a.profile_id, 'provider': a.provider, 'model': a.model,
                'status': 'failed', 'category': a.category, 'context': a.context} for a in attempts)
            if not attempts:
                failed_attempts.append({'status': 'failed', 'category': 'validation' if isinstance(exc, (CompletionValidationError, CompletionRetryableError)) else 'provider'})
            # Connection/auth errors are not repaired by subdividing 2,000 cues.
            if not isinstance(exc, (CompletionValidationError, CompletionRetryableError)):
                service_blocked = True
            else:
                consecutive_invalid += 1
                if consecutive_invalid >= 8:
                    budget_exhausted = True

        def payload_for(selected):
            first, last = selected[0]['id'] - 1, selected[-1]['id']
            payload = p._chunk_payload(cues, _TranslationChunk(first, last, p.context_cues),
                chunk_index=first // max(1, p.max_cues_per_request) + 1,
                chunk_count=len(chunks), glossary=terms, target_language=target_language, source_stage=source_stage)
            payload['core_document']['cues'] = selected
            # Give the translator a lossless view of nearby spoken units.  The
            # output contract still addresses original cue IDs, but the model
            # can now see when SenseVoice split one phrase across cues.
            left = max(0, first - 4)
            right = min(len(cues), last + 4)
            nearby = cues[left:right]
            dialogue_units = reconstruct_dialogue_units(nearby, max_gap_ms=900)
            # A pathological ASR cue must not be duplicated into the prompt;
            # the normal cue-size limiter remains the source of truth.
            if sum(len(unit.source) for unit in dialogue_units) <= 4_000:
                payload['dialogue_units'] = [unit.as_prompt_item() for unit in dialogue_units]
            prior = [dict(e['source'], text=e['text']) for i, e in entries.items() if i <= first and e['state'] == 'ready']
            if p.context_cues and prior:
                payload['previous_translations'] = prior[-p.context_cues:]
            prompt = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            if p._request_chars(system, prompt) > p.max_request_chars:
                payload.pop('previous_translations', None)
                # The semantic aid is optional; never let it make an otherwise
                # valid translation chunk exceed the provider budget.
                if p._request_chars(system, json.dumps(payload, ensure_ascii=False, separators=(',', ':'))) > p.max_request_chars:
                    payload.pop('dialogue_units', None)
            while p._request_chars(system, json.dumps(payload, ensure_ascii=False, separators=(',', ':'))) > p.max_request_chars and (payload['context_before'] or payload['context_after']):
                if payload['context_before']:
                    payload['context_before'].pop(0)
                if payload['context_after']:
                    payload['context_after'].pop()
            return payload

        def translate(selected, repair=False):
            nonlocal provider_retries, service_blocked, consecutive_invalid
            if not selected or service_blocked or budget_exhausted:
                return
            interrupt()
            selected = [dict(c, text=entries[c['id']].get('audio_source') or c['text']) for c in selected]
            payload = payload_for(selected)
            if repair:
                payload['repair'] = [{'id': c['id'], 'draft': entries[c['id']]['text'],
                    'issue': entries[c['id']]['issue']} for c in selected]
                payload['instruction'] = ('Repair only these cues using context and any audio evidence. Translate residual source-language text. '
                    'If an ASR fragment remains irrecoverable, use the narrowest natural expression supported by the rest of the utterance. '
                    'Do not invent a specific occupation, relationship or name. Do not copy ambiguous kana into Chinese. Preserve intent and IDs.')
            prompt = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            if p._request_chars(system, prompt) > p.max_request_chars:
                if len(selected) > 1:
                    middle = len(selected) // 2
                    translate(selected[:middle], repair)
                    translate(selected[middle:], repair)
                else:
                    entries[selected[0]['id']]['issue'] = '字幕与上下文超过服务容量，请调整服务容量'
                return
            save('repairing' if repair else 'translating', f"{'局部修复' if repair else '翻译'}字幕 {selected[0]['id']}–{selected[-1]['id']}，已完成部分已保存")
            try:
                result = p._complete_with_validator('translation', prompt, system_prompt=system,
                    language=target_language, check_interrupt=check_interrupt,
                    # Structural acceptance preserves the whole valid response before semantic repair.
                    validator=lambda response: p._validate_chunk_response(response, selected, language='und'),
                    attempt_context=f"agent translation cues {selected[0]['id']}-{selected[-1]['id']}")
            except (CompletionValidationError, ProviderUnavailableError) as exc:
                failure(exc)
                if service_blocked and provider_retries < 2:
                    provider_retries += 1
                    save('recovering_service', f'服务请求未完成，保留进度并进行第 {provider_retries}/2 次恢复尝试')
                    for _ in range(provider_retries * 10):
                        interrupt()
                        time.sleep(.1)
                    service_blocked = False
                    return translate(selected, repair)
                if not service_blocked and len(selected) > 1:
                    if '字幕结构异常已自动拆分修复，正常译文已保留。' not in p.warnings:
                        p.warnings.append('字幕结构异常已自动拆分修复，正常译文已保留。')
                    middle = len(selected) // 2
                    translate(selected[:middle], repair)
                    translate(selected[middle:], repair)
                else:
                    for cue in selected:
                        entries[cue['id']]['issue'] = '翻译服务暂不可用' if service_blocked else '模型未返回有效字幕结构'
                save('saved', '本次请求未完成；已保存其他字幕，准备下一步恢复')
                return
            for cue in result.document['cues']:
                entry = entries[cue['id']]
                issue = quality_issue(cue['text'], target_language, terms.values())
                entry.update(text=cue['text'], issue=issue, provider=result.provider, model=result.model,
                             state='pending' if issue else ('draft' if p.quality_review else 'ready'))
            consecutive_invalid = 0
            save('saved', f"字幕 {selected[0]['id']}–{selected[-1]['id']} 已保存，问题句将单独修复")

        def listen(selected):
            if not selected or not recheck_audio or service_blocked:
                return
            selected = [c for c in selected if not entries[c['id']].get('audio_checked')][:6]
            if not selected:
                return
            interrupt()
            for c in selected:
                entries[c['id']]['audio_checked'] = True
            save('listening', f'对 {len(selected)} 处反复未通过的字幕局部复听')
            try:
                replacements = recheck_audio(selected)
            except TranslationInterrupted:
                raise
            except Exception:
                replacements = {}
                p.warnings.append('局部复听暂不可用，已保留原文与译文等待恢复。')
            p.audio_recheck_count += len(selected)
            for c in selected:
                text = replacements.get(c['id'])
                if isinstance(text, str) and text.strip():
                    entries[c['id']]['audio_source'] = text.strip()
                    entries[c['id']]['issue'] = '已获得局部音频证据，等待重译'
            save('saved', '局部复听证据已保存')

        def review(selected, split=True, audio_round=True):
            nonlocal consecutive_invalid
            if not selected or service_blocked or budget_exhausted:
                return
            interrupt()
            selected = [dict(c, text=entries[c['id']].get('audio_source') or c['text']) for c in selected]
            payload = payload_for(selected)
            draft_doc = {'schema_version': document['schema_version'], 'cues': [dict(c, text=entries[c['id']]['text']) for c in selected]}
            _, segments = parse_document(draft_doc, language=target_language)
            draft = AdvancedStageResult(draft_doc, segments, document_json(draft_doc),
                entries[selected[0]['id']]['provider'], entries[selected[0]['id']]['model'], 'stop', 0, 0)
            save('reviewing', f"审校字幕 {selected[0]['id']}–{selected[-1]['id']}，保留已生成译文")
            try:
                checked, audio_ids = p._review_translation(payload, selected, draft, target_language,
                    check_interrupt, allow_audio=audio_round and bool(recheck_audio) and any(not entries[c['id']].get('audio_checked') for c in selected))
            except (CompletionValidationError, ProviderUnavailableError) as exc:
                failure(exc)
                if not service_blocked and split and len(selected) > 1:
                    middle = len(selected) // 2
                    review(selected[:middle], audio_round=audio_round)
                    review(selected[middle:], audio_round=audio_round)
                else:
                    for c in selected:
                        entries[c['id']]['issue'] = '译文已保存，审校尚未通过'
                return
            for c in checked.document['cues']:
                entries[c['id']].update(text=c['text'], state='ready', issue='')
            consecutive_invalid = 0
            audio_cues = [c for c in selected if c['id'] in audio_ids and not entries[c['id']].get('audio_checked')]
            if audio_cues and recheck_audio:
                # Save accepted edits before any slow or fallible audio tool.
                for c in audio_cues:
                    entries[c['id']].update(state='draft', issue='等待局部复听', audio_checked=True)
                save('listening', f'复听 {len(audio_cues)} 处有歧义对白')
                try:
                    replacements = recheck_audio(audio_cues)
                except TranslationInterrupted:
                    raise
                except Exception:
                    replacements = {}
                p.audio_recheck_count += len(audio_cues)
                for c in audio_cues:
                    text = replacements.get(c['id'])
                    if text:
                        entries[c['id']]['audio_source'] = text
                        entries[c['id']]['state'] = 'pending'
                        entries[c['id']]['issue'] = '复听后重译'
                        translate([dict(c, text=text)], repair=True)
                review([c for c in selected if entries[c['id']]['state'] in {'draft', 'ready'}], split=False, audio_round=False)
            save('saved', '审校结果已保存')

        try:
            chunks = p._plan_translation_chunks(cues, system_prompt=system, glossary=terms,
                target_language=target_language, source_stage=source_stage)
        except ProviderUnavailableError:
            # One oversized cue must not prevent planning or saving every other cue.
            chunks = [_TranslationChunk(start, min(len(cues), start + p.max_cues_per_request), p.context_cues)
                for start in range(0, len(cues), p.max_cues_per_request)]
        # Import only checkpoints bound to this exact source, model and prompt identity.
        if path and not path.exists():
            legacy_identity = json.dumps(['context-translation-v3', document, p.cache_identity, p.quality_review,
                system, terms, target_language], ensure_ascii=False, sort_keys=True)
            legacy_root = Path(checkpoint_dir) / hashlib.sha256(legacy_identity.encode()).hexdigest()
            for legacy in legacy_root.glob('*.json'):
                try:
                    saved = json.loads(legacy.read_text(encoding='utf-8'))
                    old_cues = saved['document']['cues']
                    expected = [entries[c['id']]['source'] for c in old_cues]
                    verified, _ = p._validate_chunk_response(CompletionResponse(json.dumps(saved['document']),
                        saved['provider'], saved['model'], finish_reason='stop'), expected,
                        language=target_language, allowed_terms=tuple(terms.values()))
                    for c in verified['cues']:
                        entries[c['id']].update(text=c['text'], state='ready', provider=saved['provider'], model=saved['model'])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        save('planning', '已建立字幕执行计划：翻译 → 局部修复 → 自动审校 → 输出')
        for chunk in chunks:
            pending = [c for c in cues[chunk.start:chunk.end] if entries[c['id']]['state'] == 'pending']
            translate(pending)
            # Semantic failures are isolated immediately; successful siblings never return here.
            for _ in range(self.repair_rounds):
                for c in pending:
                    if entries[c['id']]['state'] == 'pending':
                        translate([c], repair=True)
            stubborn = [c for c in pending if entries[c['id']]['state'] == 'pending']
            listen(stubborn)
            for c in stubborn:
                if entries[c['id']].get('audio_source'):
                    translate([c], repair=True)
            review([c for c in cues[chunk.start:chunk.end] if entries[c['id']]['state'] == 'draft'])
            if service_blocked or budget_exhausted:
                break
        # A final narrow pass can now use the translated context from the entire first pass.
        if not service_blocked:
            for c in cues:
                if entries[c['id']]['state'] == 'pending':
                    translate([c], repair=True)
                    if entries[c['id']]['state'] == 'pending' and entries[c['id']]['text']:
                        # Change tools after repeated generation failures: the editor evaluates the saved draft.
                        review([c], split=False, audio_round=False)
            for chunk in chunks:
                review([c for c in cues[chunk.start:chunk.end] if entries[c['id']]['state'] == 'draft'], split=False)
        unresolved = [i for i, e in entries.items() if e['state'] != 'ready']
        if unresolved:
            message = ('翻译服务暂不可用，进度已保存；服务恢复后可继续' if service_blocked else
                f'已保留 {len(cues) - len(unresolved)}/{len(cues)} 条完成结果，{len(unresolved)} 条等待继续修复或审校')
            if budget_exhausted:
                message = '模型连续返回无效结构，自动修复预算已用尽；进度已保存，可调整服务后继续'
            save('waiting_service' if service_blocked else 'needs_attention', message)
            raise AgentNeedsAttention(p.agent_summary)
        save('completed', f'全部 {len(cues)} 条字幕已通过检查')
        final, segments = parse_document({'schema_version': document['schema_version'],
            'cues': [dict(c, text=entries[c['id']]['text']) for c in cues]}, language=target_language)
        calls = p._successful_calls[calls_before:]
        models = list(dict.fromkeys(e['model'] for e in entries.values()))
        providers = list(dict.fromkeys(e['provider'] for e in entries.values()))
        return AdvancedStageResult(final, segments, document_json(final),
            providers[0] if len(providers) == 1 else 'mixed', ','.join(models), 'stop',
            len(calls) + failed_calls, sum(r.provider_attempts for r in calls) + len(failed_attempts),
            tuple(failed_attempts) + tuple(a for r in calls for a in r.attempts))
