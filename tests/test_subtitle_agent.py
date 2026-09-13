import json

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.services.advanced_pipeline_service import AdvancedPipelineService as CurrentPipeline, document_from_segments




class LegacyPipeline(CurrentPipeline):
    """Explicit compatibility coverage for the retired per-cue protocol."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.semantic_units = False

AdvancedPipelineService = LegacyPipeline

def source(count=4):
    return document_from_segments([SubtitleSegment(i, i, i + .8, 'こんにちは', 'ja') for i in range(1, count + 1)])


class Translator:
    def __init__(self, bad=2, persistent=False, bad_review=False):
        self.calls = []
        self.bad, self.persistent, self.bad_review = bad, persistent, bad_review

    def complete(self, prompt, **kwargs):
        p = json.loads(prompt)
        self.calls.append(p)
        if p['task'] == 'subtitle_translation_review':
            value = {'edits': [{'id': 9999, 'text': '错误'}] if self.bad_review else []}
        else:
            value = {'cues': [{'id': c['id'], 'text': 'こんにちは' if c['id'] == self.bad and (self.persistent or len(self.calls) == 1) else '你好'} for c in p['core_document']['cues']]}
        return CompletionResponse(json.dumps(value, ensure_ascii=False), 'test', 'test', finish_reason='stop')


def test_agent_repairs_only_bad_cue_and_reuses_durable_results(tmp_path):
    client = Translator()
    pipeline = AdvancedPipelineService({}, completion_client=client)
    result = pipeline.translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert [s.text for s in result.segments] == ['你好'] * 4
    assert [[c['id'] for c in p['core_document']['cues']] for p in client.calls] == [[1, 2, 3, 4], [2]]
    fresh = AdvancedPipelineService({}, completion_client=client)
    assert fresh.translate(source(), content_profile='general', checkpoint_dir=tmp_path).completion_requests == 0
    assert len(client.calls) == 2


def test_agent_keeps_review_draft_and_finishes_other_cues(tmp_path):
    from video_subtitle.infra.errors import AgentNeedsAttention
    client = Translator(persistent=True)
    pipeline = AdvancedPipelineService({}, completion_client=client)
    with pytest.raises(AgentNeedsAttention) as caught:
        pipeline.translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    report = caught.value.summary
    assert report['ready'] == 3
    assert report['unresolved_ids'] == [2]
    client.bad = None
    before = len(client.calls)
    result = AdvancedPipelineService({}, completion_client=client).translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert len(result.segments) == 4
    assert [[c['id'] for c in p['core_document']['cues']] for p in client.calls[before:]] == [[2]]


def test_agent_review_failure_never_retranslates_valid_draft(tmp_path):
    from video_subtitle.infra.errors import AgentNeedsAttention
    client = Translator(bad=None, bad_review=True)
    pipeline = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client)
    with pytest.raises(AgentNeedsAttention):
        pipeline.translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert len([p for p in client.calls if p['task'] == 'subtitle_translation_chunk']) == 1
    client.bad_review = False
    before = len(client.calls)
    result = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client).translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert len(result.segments) == 4
    assert all(p['task'] == 'subtitle_translation_review' for p in client.calls[before:])


def test_connection_failure_has_global_retry_bound_and_saves_every_cue(tmp_path, monkeypatch):
    from video_subtitle.infra.errors import AgentNeedsAttention, ProviderUnavailableError
    monkeypatch.setattr('video_subtitle.services.subtitle_agent.time.sleep', lambda _: None)
    class Offline:
        calls = 0
        def complete(self, *args, **kwargs):
            self.calls += 1
            raise ProviderUnavailableError('HTTP 503')
    client = Offline()
    service = AdvancedPipelineService({}, completion_client=client)
    with pytest.raises(AgentNeedsAttention) as caught:
        service.translate(source(2555), content_profile='general', checkpoint_dir=tmp_path)
    assert client.calls == 3
    assert caught.value.summary['pending'] == 2555
    assert caught.value.summary['action'] == 'waiting_service'


def test_registry_restores_attention_and_manual_edit_is_reviewed(config_manager, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from video_subtitle.api.app import create_app
    from video_subtitle.api.deps import get_state
    from video_subtitle.domain.enums import InputType, TaskStatus
    from video_subtitle.services.task_service import TaskRegistry
    client = Translator(bad=1, persistent=True)
    monkeypatch.setattr('video_subtitle.services.advanced_pipeline_service.build_completion_client', lambda *a: client)
    config_manager.update({'translation': {'quality_review': True, 'semantic_units': False}})
    media = tmp_path / 'input.srt'
    media.write_text('1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n', encoding='utf-8')
    registry = TaskRegistry(config_manager)
    task = registry.create(media, InputType.SUBTITLE, source_lang='ja')
    task.thread.join(10)
    assert task.progress.status == TaskStatus.NEEDS_ATTENTION
    assert task.error is None
    record = (registry._store / f'{task.task_id}.json').read_text(encoding='utf-8')
    assert 'api_key' not in record
    app = create_app(config_manager)
    restored = get_state().tasks.get(task.task_id)
    assert restored.progress.status == TaskStatus.NEEDS_ATTENTION
    with TestClient(app) as api:
        api.headers['X-VideoSubtitle-Token'] = api.get('/api/session').json()['token']
        assert api.get(f'/api/tasks/{task.task_id}/artifacts/original').status_code == 200
        listing = api.get(f'/api/tasks/{task.task_id}/agent/cues').json()
        assert listing['total'] == 1
        assert api.post(f'/api/tasks/{task.task_id}/agent/cues', json={'cue_id': 1, 'text': 'こんにちは'}).status_code == 422
        assert api.post(f'/api/tasks/{task.task_id}/agent/cues', json={'cue_id': 1, 'text': '你好'}).status_code == 200
        before = len(client.calls)
        assert api.post(f'/api/tasks/{task.task_id}/resume').status_code == 200
        restored.thread.join(10)
        assert restored.progress.status == TaskStatus.FINISHED
        assert all(p['task'] == 'subtitle_translation_review' for p in client.calls[before:])
        assert '你好' in api.get(f'/api/tasks/{task.task_id}/artifacts/translated').text
    again = TaskRegistry(config_manager).get(task.task_id)
    assert again.progress.status == TaskStatus.FINISHED
    assert again.result.chinese_srt.exists()


def test_interruption_after_commit_does_not_repeat_translation(tmp_path):
    from video_subtitle.infra.errors import TranslationInterrupted
    client = Translator(bad=None)
    service = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client)
    def update(summary):
        if summary['draft'] == 4:
            raise TranslationInterrupted('cancel')
    with pytest.raises(TranslationInterrupted):
        service.translate(source(), content_profile='general', checkpoint_dir=tmp_path, on_agent_update=update)
    result = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client).translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert result.completion_requests == 1
    assert [p['task'] for p in client.calls] == ['subtitle_translation_chunk', 'subtitle_translation_review']


def test_stubborn_translation_uses_persisted_audio_evidence(tmp_path):
    class NeedsEvidence(Translator):
        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            if payload.get('core_document', {}).get('cues', [{}])[0].get('text') == 'corrected source':
                self.bad = None
            return super().complete(prompt, **kwargs)
    client = NeedsEvidence(bad=1, persistent=True)
    heard = []
    def listen(cues):
        heard.extend(c['id'] for c in cues)
        return {1: 'corrected source'}
    result = AdvancedPipelineService({}, completion_client=client).translate(source(1), content_profile='general', checkpoint_dir=tmp_path, recheck_audio=listen)
    assert heard == [1]
    assert result.segments[0].text == '你好'
    saved = json.loads(next(tmp_path.rglob('state.json')).read_text(encoding='utf-8'))
    assert saved['entries'][0]['source']['text'] == 'こんにちは'
    assert saved['entries'][0]['audio_source'] == 'corrected source'


def test_sensevoice_word_evidence_survives_subtitle_grouping():
    from video_subtitle.infra.asr_providers import _split_words_by_time
    pieces = _split_words_by_time(['こん', 'にちは'], [[0, 400], [400, 900]], 10)
    assert pieces[0].words == [{'word': 'こん', 'start': 10., 'end': 10.4}, {'word': 'にちは', 'start': 10.4, 'end': 10.9}]


def test_oversized_cue_does_not_stop_other_cues(tmp_path):
    from video_subtitle.infra.errors import AgentNeedsAttention
    client = Translator(bad=None)
    service = AdvancedPipelineService({}, completion_client=client)
    service.max_request_chars = 4096
    document = source(2)
    document['cues'][0]['text'] = '長い' * 5000
    with pytest.raises(AgentNeedsAttention) as caught:
        service.translate(document, content_profile='general', checkpoint_dir=tmp_path)
    assert caught.value.summary['ready'] == 1
    assert caught.value.summary['unresolved_ids'] == [1]
    assert len(client.calls) == 1


def test_same_source_lease_prevents_concurrent_checkpoint_overwrite(tmp_path):
    from video_subtitle.services.artifact_service import FinalSubtitlePublisher
    from video_subtitle.infra.errors import AgentNeedsAttention
    client = Translator(bad=None)
    service = AdvancedPipelineService({}, completion_client=client)
    with FinalSubtitlePublisher()._target_lock(tmp_path / 'agent-work'):
        with pytest.raises(AgentNeedsAttention, match='另一个任务'):
            service.translate(source(), content_profile='general', checkpoint_dir=tmp_path)
    assert client.calls == []
    assert len(service.translate(source(), content_profile='general', checkpoint_dir=tmp_path).segments) == 4
