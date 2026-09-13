import json
from pathlib import Path
import pytest
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.services.advanced_pipeline_service import AdvancedPipelineService as CurrentPipeline, document_from_segments



class LegacyPipeline(CurrentPipeline):
    """Explicit compatibility coverage for the retired per-cue protocol."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.semantic_units = False

AdvancedPipelineService = LegacyPipeline

class Translator:
    def __init__(self): self.calls=[]
    def complete(self,prompt,**kwargs):
        p=json.loads(prompt);self.calls.append((p,kwargs))
        if p['task']=='subtitle_translation_review':
            return CompletionResponse(json.dumps({'edits':[{'id':'1','text':'今天头疼了吗？'}],'audio_recheck_ids':[]},ensure_ascii=False),'test',finish_reason='stop')
        return CompletionResponse(json.dumps({'cues':[{'id':1,'text':'希望你今天头疼。'}]},ensure_ascii=False),'test',finish_reason='stop')

def test_translation_is_edited_automatically_and_only_final_text_cached(tmp_path):
    client=Translator();service=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    source=document_from_segments([SubtitleSegment(1,1,3,'Have you had a headache today?','en')])
    result=service.translate(source,content_profile='general',checkpoint_dir=tmp_path)
    assert result.segments[0].text=='今天头疼了吗？'
    assert result.completion_requests==2
    assert [p['task'] for p,_ in client.calls]==['subtitle_translation_chunk','subtitle_translation_review']
    assert all(k['thinking'] is None for _,k in client.calls)
    cached=service.translate(source,content_profile='general',checkpoint_dir=tmp_path)
    assert cached.document==result.document
    assert cached.completion_requests==0
    assert len(client.calls)==2

def test_audio_recheck_is_internal_and_bounded():
    class NeedsAudio(Translator):
        def complete(self,prompt,**kwargs):
            result=super().complete(prompt,**kwargs)
            if json.loads(prompt)['task']=='subtitle_translation_review':
                result=CompletionResponse(json.dumps({'edits':[],'audio_recheck_ids':[1]}),'test',finish_reason='stop')
            return result
    client=NeedsAudio();service=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    source=document_from_segments([SubtitleSegment(1,1,3,'Hope you had a headache today','en')])
    requests=[]
    def reread(cues): requests.append(cues);return {1:'Have you had a headache today?'}
    result=service.translate(source,content_profile='general',recheck_audio=reread)
    assert len(requests)==1
    assert result.completion_requests==4
    assert client.calls[2][0]['core_document']['cues'][0]['text']=='Have you had a headache today?'

def test_whisper_windows_are_bounded_and_cover_the_complete_audio(tmp_path):
    import numpy as np, soundfile as sf
    from video_subtitle.infra.asr_providers import _iter_asr_windows
    audio=tmp_path/'long.wav';sf.write(str(audio),np.zeros(95*8000),8000)
    windows=[]
    for path,offset,left,right in _iter_asr_windows(audio,30):
        assert sf.info(str(path)).duration<=34
        windows.append((left,right))
    assert windows==[(0,30),(30,60),(60,90),(90,95)]
    assert not path.exists()


def test_review_failure_counts_consumed_draft_and_caches_split_parent(tmp_path):
    class SplittingEditor:
        calls = 0
        def complete(self, prompt, **kwargs):
            self.calls += 1
            p = json.loads(prompt)
            if p['task'] == 'subtitle_translation_review':
                edits = [{'id': 999, 'text': 'bad'}] if len(p['source']) > 1 else []
                return CompletionResponse(json.dumps({'edits': edits}), 'test', finish_reason='stop')
            return CompletionResponse(json.dumps({'cues': [{'id': c['id'], 'text': '你好'} for c in p['core_document']['cues']]}), 'test', finish_reason='stop')
    client = SplittingEditor()
    service = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client)
    source = document_from_segments([SubtitleSegment(i, i, i + .5, 'hello', 'en') for i in (1, 2)])
    first = service.translate(source, content_profile='general', checkpoint_dir=tmp_path)
    assert first.completion_requests == client.calls == 4
    second = service.translate(source, content_profile='general', checkpoint_dir=tmp_path)
    assert second.completion_requests == 0
    assert client.calls == 4
    assert first.document == second.document


def test_relisten_retranslates_only_affected_cues():
    class PartialRepair:
        def __init__(self): self.requests = []
        def complete(self, prompt, **kwargs):
            p = json.loads(prompt); self.requests.append(p)
            if p['task'] == 'subtitle_translation_review':
                return CompletionResponse(json.dumps({'edits': [], 'audio_recheck_ids': [2]}), 'test', finish_reason='stop')
            return CompletionResponse(json.dumps({'cues': [{'id': c['id'], 'text': '译文' + str(c['id'])} for c in p['core_document']['cues']]}), 'test', finish_reason='stop')
    client = PartialRepair()
    service = AdvancedPipelineService({'translation': {'quality_review': True}}, completion_client=client)
    source = document_from_segments([SubtitleSegment(i, i, i + .5, 'hello', 'en') for i in (1, 2, 3)])
    result = service.translate(source, content_profile='general', recheck_audio=lambda cues: {2: 'repaired'})
    assert [c['id'] for c in client.requests[2]['core_document']['cues']] == [2]
    assert [c['id'] for c in client.requests[3]['draft']] == [1, 2, 3]
    assert len(result.segments) == 3


def test_full_recognition_checkpoint_reuses_source_and_invalidates_changed_media(config_manager, tmp_path, monkeypatch):
    from video_subtitle.services.task_service import TaskService, ManagedTask
    from video_subtitle.domain.enums import InputType
    config_manager.update({'translation': {'enabled': False}})
    service = TaskService(config_manager)
    media = tmp_path / 'movie.mp4'; media.write_bytes(b'original')
    calls = []
    def prepare(*args, **kwargs):
        audio = tmp_path / 'prepared.wav'; audio.write_bytes(b'audio'); return audio
    def transcribe(*args, **kwargs):
        calls.append(1); return [SubtitleSegment(1, 0, 1, 'hello', 'en')]
    monkeypatch.setattr(service.audio, 'extract_audio', prepare)
    monkeypatch.setattr(service.asr, 'transcribe', transcribe)
    for i in range(2):
        service.run_video(media, None, ManagedTask('resume-' + str(i), media, InputType.VIDEO))
    assert len(calls) == 1
    media.write_bytes(b'changed')
    service.run_video(media, None, ManagedTask('changed', media, InputType.VIDEO))
    assert len(calls) == 2


def test_word_timing_splits_at_sentence_and_keeps_short_reply_visible(config_manager, monkeypatch):
    from video_subtitle.services.asr_service import ASRService
    from video_subtitle.infra.models import AsrTranscript, AsrSegment
    words = [{'word': text, 'start': i, 'end': i + .8} for i, text in enumerate(['I', ' hope', ' so', ' too.', ' We', ' should', ' go', ' now.'])]
    transcript = AsrTranscript('en', 20, [AsrSegment(0, 7.8, 'sentence', words=words),
        AsrSegment(10, 10.02, 'Yes.', words=[{'word': 'Yes.', 'start': 10, 'end': 10.02}])], 'test', 'test')
    service = ASRService(config_manager)
    monkeypatch.setattr(service, 'transcribe_transcript', lambda *a, **k: transcript)
    cues = service.transcribe(Path('unused.wav'))
    assert [c.text for c in cues] == ['I hope so too.', 'We should go now.', 'Yes.']
    assert [(c.start, c.end) for c in cues] == [(0, 3.8), (4, 7.8), (10, 10.5)]


def test_cache_only_task_cleanup_does_not_wait_for_another_asr(config_manager, monkeypatch):
    from video_subtitle.services.asr_service import ASRService
    class BusyASR:
        def __enter__(self): raise AssertionError('must not acquire another task ASR lock')
        def __exit__(self, *args): pass
    service = ASRService(config_manager)
    monkeypatch.setattr(service, '_semaphore', BusyASR())
    service.release_all()
