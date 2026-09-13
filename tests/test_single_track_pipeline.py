import json

import pytest

from video_subtitle.config.workflows import workflow_config_patch
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse, CompletionValidationError
from video_subtitle.services.advanced_pipeline_service import AdvancedPipelineService as CurrentPipeline, document_from_segments
from video_subtitle.services.task_service import TaskService, _TaskConfigView
from video_subtitle.services.task_service import ManagedTask, TaskRegistry
from video_subtitle.domain.enums import InputType, TaskStatus
from video_subtitle.infra.errors import AgentNeedsAttention




class LegacyPipeline(CurrentPipeline):
    """Explicit compatibility coverage for the retired per-cue protocol."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.semantic_units = False

AdvancedPipelineService = LegacyPipeline

class EchoCompletion:
    def __init__(self, mutate=None):
        self.calls = []
        self.mutate = mutate

    def complete(self, prompt, **options):
        payload = json.loads(prompt)
        self.calls.append((payload, options))
        cues = [dict(cue, text='校正译文') for cue in payload['core_document']['cues']]
        if self.mutate:
            cues = self.mutate(cues)
        return CompletionResponse(json.dumps({'cues': cues}), 'test', 'test', {}, 'stop')


def test_correction_consumes_one_document_and_chunks_with_stable_timing():
    client = EchoCompletion()
    config = {'llm': {'fallback_chain': ['test'], 'profiles': {'test': {'max_cues_per_request': 2}}}}
    service = AdvancedPipelineService(config, completion_client=client)
    source = document_from_segments([SubtitleSegment(i, i, i + .8, 'hello', 'en') for i in range(1, 6)])
    result = service.correct(source, language='en', content_profile='general')
    assert result.completion_requests == 3
    assert [cue['start_ms'] for cue in result.document['cues']] == [1000, 2000, 3000, 4000, 5000]
    assert all('tracks' not in payload for payload, _ in client.calls)
    assert all(payload['task'] == 'subtitle_correction_chunk' for payload, _ in client.calls)


def test_default_translation_rejects_dropped_cues():
    service = AdvancedPipelineService({}, completion_client=EchoCompletion(lambda cues: cues[:-1]))
    source = document_from_segments([SubtitleSegment(1, 0, 1, 'hello', 'en')])
    with pytest.raises(AgentNeedsAttention):
        service.translate(source, content_profile='general')


def test_effective_task_configuration_is_frozen(config_manager):
    view = _TaskConfigView(config_manager, {'workflow': {'mode': 'advanced'}})
    before = view.get()
    config_manager.update({'asr': {'language': 'ja'}, 'translation': {'enabled': False}})
    assert view.get() == before


def test_transcription_only_advanced_does_not_construct_remote_pipeline(config_manager):
    config_manager.update({'translation': {'enabled': False}})
    service = TaskService(config_manager, workflow_config_patch('advanced'))
    assert service.json_pipeline is None


@pytest.mark.parametrize('mode', ['single_track', 'basic', 'advanced'])
@pytest.mark.parametrize('kind', ['video', 'audio', 'subtitle'])
def test_real_pipeline_from_one_asr_or_srt_preserves_source_and_publishes(
    config_manager, tmp_path, monkeypatch, mode, kind,
):
    source = tmp_path / ('sample' + {'video': '.mp4', 'audio': '.wav', 'subtitle': '.srt'}[kind])
    source.write_text('1\n00:00:00,000 --> 00:00:01,000\nhello\n', encoding='utf-8')
    original_bytes = source.read_bytes()
    audio = tmp_path / 'prepared.wav'
    audio.write_bytes(b'audio')
    service = TaskService(config_manager, workflow_config_patch(mode))
    completion = EchoCompletion()
    service.json_pipeline = AdvancedPipelineService({}, completion_client=completion)
    calls = []

    def transcribe(*args, **kwargs):
        calls.append(kwargs.get('asr_config_override'))
        for pct in (0, 50, 100):
            args[1](pct, '识别测试')
            assert callbacks.progress.overall_progress == 15 + round(30 * pct / 100)
        return [SubtitleSegment(1, 0, 1, 'hello', 'en')]

    monkeypatch.setattr(service.asr, 'transcribe', transcribe)
    monkeypatch.setattr(service.audio, 'extract_audio', lambda *a, **k: audio)
    monkeypatch.setattr(service.audio, 'prepare_audio', lambda *a, **k: audio)
    callbacks = ManagedTask('single-test', source, InputType(kind))
    result = (service.run_subtitle(source, 'en', None, callbacks) if kind == 'subtitle'
              else getattr(service, 'run_' + kind)(source, None, callbacks))
    assert len(calls) == (0 if kind == 'subtitle' else 1)
    assert len(completion.calls) == 1
    assert source.read_bytes() == original_bytes
    assert 'hello' in result.original_srt.read_text(encoding='utf-8')
    assert '校正译文' in result.chinese_srt.read_text(encoding='utf-8')
    assert '00:00:00,000 --> 00:00:01,000' in result.chinese_srt.read_text(encoding='utf-8')
    summary = result.processing_summary['json_pipeline']
    assert summary['completion_requests'] == len(completion.calls)
    assert completion.calls[0][0]['task'] == 'subtitle_translation_chunk'
    assert 'correction' not in summary
    assert len(completion.calls) == 1
    if kind != 'subtitle':
        assert not audio.exists()


def test_recognition_only_registry_accepts_disabled_remote_service(config_manager, tmp_path):
    config_manager.update({'translation': {'enabled': False}})
    source = tmp_path / 'input.srt'
    source.write_text('1\n00:00:00,000 --> 00:00:01,000\nhello\n', encoding='utf-8')
    task = TaskRegistry(config_manager).create(
        source, InputType.SUBTITLE, workflow_mode='advanced', translation_profile='not-configured',
    )
    task.thread.join(timeout=5)
    assert task.progress.status == TaskStatus.FINISHED
    assert task.result.processing_summary['json_pipeline']['completion_requests'] == 0


def test_task_paths_do_not_drift_after_settings_change(config_manager, tmp_path):
    view = _TaskConfigView(config_manager, {})
    before = view.model_dir()
    config_manager.update({'paths': {'model_dir': str(tmp_path / 'different')}})
    assert view.model_dir() == before


def test_cancelled_audio_conversion_removes_partial_wav(config_manager, tmp_path, monkeypatch):
    from pathlib import Path
    from video_subtitle.services.audio_service import AudioService
    source = tmp_path / 'sample.mp3'
    source.write_bytes(b'media')
    service = AudioService(config_manager)
    outputs = []

    def cancelled(cmd, **kwargs):
        output = Path(cmd[-1])
        output.write_bytes(b'partial')
        outputs.append(output)
        raise RuntimeError('任务已取消')

    monkeypatch.setattr(service, '_run_media_probe', cancelled)
    with pytest.raises(RuntimeError, match='任务已取消'):
        service.prepare_audio(source)
    assert outputs and not outputs[0].exists()


def test_cancellation_after_response_prevents_next_chunk():
    from video_subtitle.infra.errors import TranslationInterrupted
    completion = EchoCompletion()
    service = AdvancedPipelineService(
        {'llm': {'fallback_chain': ['x'], 'profiles': {'x': {'max_cues_per_request': 1}}}},
        completion_client=completion,
    )
    source = document_from_segments([SubtitleSegment(i, i, i + 1, 'hello', 'en') for i in (1, 2)])

    def interrupt():
        if completion.calls:
            raise TranslationInterrupted('cancelled')

    with pytest.raises(TranslationInterrupted):
        service.translate(source, content_profile='general', check_interrupt=interrupt)
    assert len(completion.calls) == 1


def test_quality_settings_are_sent_with_bounded_context_and_glossary():
    completion = EchoCompletion()
    service = AdvancedPipelineService({
        "translation": {"context_cues": 2, "instructions": "Use concise spoken Chinese."},
        "llm": {"fallback_chain": ["test"], "profiles": {"test": {"max_cues_per_request": 1}}},
    }, completion_client=completion)
    source = document_from_segments([SubtitleSegment(i, i, i + .8, "Atlas", "en") for i in range(1, 7)])
    service.translate(source, content_profile="general", glossary={"Atlas": "阿特拉斯"})
    assert len(completion.calls) == 6
    for payload, options in completion.calls:
        assert payload["glossary"] == {"Atlas": "阿特拉斯"}
        assert len(payload["context_before"]) <= 2
        assert len(payload["context_after"]) <= 2
        assert "Use concise spoken Chinese." in options["system_prompt"]
    assert len(completion.calls[2][0]["context_before"]) == 2


def test_service_instructions_count_toward_request_budget():
    completion = EchoCompletion()
    service = AdvancedPipelineService({"llm": {"fallback_chain": ["test"], "profiles": {
        "test": {"max_request_chars": 4096, "system_prompt": "x" * 2000},
    }}}, completion_client=completion)
    source = document_from_segments([SubtitleSegment(i, i, i + .8, "hello " * 50, "en") for i in range(1, 9)])
    service.translate(source, content_profile="general")
    assert len(completion.calls) > 1
    for payload, options in completion.calls:
        assert service._request_chars(options["system_prompt"], json.dumps(payload, ensure_ascii=False, separators=(",", ":"))) <= 4096


def test_registry_freezes_default_glossary(config_manager, tmp_path, monkeypatch):
    captured = []
    config_manager.update({"translation": {"glossary": {"Atlas": "阿特拉斯"}}})
    source = tmp_path / "sample.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nAtlas\n", encoding="utf-8")
    def run(self, path, source_lang, glossary, callbacks):
        captured.append(glossary)
        from video_subtitle.domain.models import TaskResult
        return TaskResult(path, path, "en", 1, .01)
    monkeypatch.setattr(TaskService, "run_subtitle", run)
    task = TaskRegistry(config_manager).create(source, InputType.SUBTITLE)
    task.thread.join(timeout=3)
    config_manager.update({"translation": {"glossary": {}}})
    assert captured == [{"Atlas": "阿特拉斯"}]
