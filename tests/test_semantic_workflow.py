import json
import pytest
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse, CompletionValidationError
from video_subtitle.infra.errors import AgentNeedsAttention, ProviderUnavailableError, TranslationInterrupted
from video_subtitle.services.advanced_pipeline_service import AdvancedPipelineService, document_from_segments
from video_subtitle.services.semantic_workflow import chinese_fluency_flags, reconstruct_dialogue_units, validate_unit_coverage, parse_semantic_translation, lay_out_translations


def source(n=4):
    return document_from_segments([SubtitleSegment(i,i*3,i*3+1,'はい。','ja') for i in range(1,n+1)])


class Client:
    def __init__(self): self.calls=[]; self.offline=False; self.flag=False; self.interrupt=False
    def complete(self,prompt,**kwargs):
        self.calls.append((prompt,kwargs['system_prompt']))
        if self.offline:raise ProviderUnavailableError('offline')
        if self.interrupt:raise TranslationInterrupted('cancelled')
        if 'ASR transcript' in kwargs['system_prompt']:
            value={'summary':'会話','terms':[{'source':'invented','target':'虚构','evidence_ids':[1]}]}
        else:
            req=json.loads(prompt)
            value={'units':[{'unit_id':u['unit_id'],'text':'你好。',
                             'uncertain':'听写有歧义' if self.flag and u['unit_id']==2 else ''} for u in req['units']]}
        return CompletionResponse(json.dumps(value,ensure_ascii=False),'test','real-model-name',finish_reason='stop')


def test_lossless_join_and_input_validation():
    cues=[{'id':1,'start_ms':0,'end_ms':400,'text':'今日は雨が'},
          {'id':2,'start_ms':410,'end_ms':900,'text':'降ってるんだけど'}]
    units=reconstruct_dialogue_units(cues)
    assert units[0].source=='今日は雨が降ってるんだけど'
    validate_unit_coverage(units,[1,2])
    cues[1]['text']=''
    with pytest.raises(ValueError):reconstruct_dialogue_units(cues)


def test_japanese_word_fragments_bridge_long_asr_gaps():
    cues=[{'id':1,'start_ms':0,'end_ms':1000,'text':'見たことあるか?好'},
          {'id':2,'start_ms':5500,'end_ms':7000,'text':'きだって言'},
          {'id':3,'start_ms':8200,'end_ms':9000,'text':'ってみなさい'}]
    units=reconstruct_dialogue_units(cues,max_gap_ms=1200)
    assert len(units)==1
    assert units[0].source=='見たことあるか?好きだって言ってみなさい'


def test_missing_duplicate_boolean_and_unknown_units_rejected():
    units=reconstruct_dialogue_units(source()['cues'])
    for rows in [[],[{'unit_id':True,'text':'好'}],[{'unit_id':9,'text':'好'}],
                 [{'unit_id':1,'text':'好'},{'unit_id':1,'text':'好'}]]:
        with pytest.raises(ValueError):parse_semantic_translation(json.dumps({'units':rows}),units)
    parsed=parse_semantic_translation(json.dumps({'units':[{'unit_id':str(u.id),'text':'好'} for u in units]}),units)
    assert set(parsed)=={u.id for u in units}


def test_short_translation_never_creates_empty_cue_or_placeholder():
    cues=[{'id':1,'start_ms':0,'end_ms':500,'text':'こんにちは'},
          {'id':2,'start_ms':500,'end_ms':1000,'text':'世界'}]
    units=reconstruct_dialogue_units(cues)
    rows=lay_out_translations(cues,units,{1:{'text':'你好'}})
    assert len(rows)==1 and rows[0]['text']=='你好'
    assert rows[0]['source_ids']==[1,2] and rows[0]['end_ms']==1000


def test_layout_conserves_complete_text_and_envelope():
    cues=[{'id':1,'start_ms':0,'end_ms':12000,'text':'原文'}]
    text='这是第一句比较长的完整话语，这也是比较长的第二句话语，但是不能把中文单词机械切断。'
    rows=lay_out_translations(cues,reconstruct_dialogue_units(cues),{1:{'text':text}})
    assert ''.join(r['text'].replace('\n','') for r in rows)==text
    assert rows[0]['start_ms']==0 and rows[-1]['end_ms']==12000
    assert all(a['end_ms']==b['start_ms'] for a,b in zip(rows,rows[1:]))
    assert all(len(line)<=16 for row in rows for line in row['text'].splitlines())
    assert all(len(row['text'].splitlines())<=2 for row in rows)
    assert all(len(row['text'].replace('\n',''))<=32 for row in rows)


def test_chinese_fluency_gate_catches_publish_blocking_fragments():
    assert chinese_fluency_flags('被别人。被别人或外国人。觉得不错。') == ('存在无谓语介词残句',)
    assert '残留日语假名' in chinese_fluency_flags('名字是ひなこ。')
    assert '片段没有独立语义' in chinese_fluency_flags('的。')
    assert chinese_fluency_flags('嗯？') == ()
    assert chinese_fluency_flags('对。') == ()
    assert chinese_fluency_flags('我希望得到其他人和海外人士的认可。') == ()


def test_default_entrypoint_checkpoint_and_actual_request_counts(tmp_path):
    client=Client();p=AdvancedPipelineService({},completion_client=client)
    assert p.semantic_units
    result=p.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    assert result.completion_requests==2 and result.model=='real-model-name'
    assert len(result.segments)==4
    saved=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    assert saved['brief_parts']['0']['terms']==[] # fabricated term rejected
    fresh=AdvancedPipelineService({},completion_client=client)
    assert fresh.translate(source(),content_profile='general',checkpoint_dir=tmp_path).completion_requests==0
    assert len(client.calls)==2


def test_review_compares_every_unit_once_and_uncertainty_is_not_task_failure(tmp_path):
    client=Client();client.flag=True
    p=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    result=p.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    calls=[json.loads(prompt) for prompt,_ in client.calls[1:]]
    assert [u['unit_id'] for u in calls[-1]['units']]==[1,2,3,4]
    assert 'review_contract' in calls[-1]
    assert result.completion_requests==3 and p.agent_summary['warning_count']==1
    assert p.warnings and len(result.segments)==4


def test_review_uncertainty_triggers_bounded_audio_recheck_and_records_evidence(tmp_path):
    client=Client();client.flag=True
    listened=[]
    def recheck(cues):
        listened.extend(cue['id'] for cue in cues)
        return {2:'いいえ。'}

    p=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    result=p.translate(source(),content_profile='general',checkpoint_dir=tmp_path,recheck_audio=recheck)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))

    assert listened == [2]
    assert p.audio_recheck_count == 1
    assert state['entries'][1]['source']['text'] == 'はい。'
    assert state['entries'][1]['audio_recheck'] == 'いいえ。'
    assert any(json.loads(prompt).get('units', [{}])[0].get('audio_recheck_alternative') == 'いいえ。'
               for prompt, system in client.calls if 'ASR transcript' not in system)
    assert any(event['action']=='audio_recheck' for event in state['events'])
    assert len(result.segments)==4


def test_cancellation_not_swallowed_by_brief(tmp_path):
    client=Client();client.interrupt=True
    p=AdvancedPipelineService({},completion_client=client)
    with pytest.raises(TranslationInterrupted):p.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    assert len(client.calls)==1


def test_offline_stops_once_and_resumes_saved_plan(tmp_path):
    client=Client();client.offline=True
    p=AdvancedPipelineService({},completion_client=client)
    with pytest.raises(AgentNeedsAttention):p.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    assert len(client.calls)==1 and next(tmp_path.glob('semantic-*/state.json')).exists()
    client.offline=False
    result=AdvancedPipelineService({},completion_client=client).translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    assert len(result.segments)==4


def test_completed_chunks_survive_later_failure(tmp_path):
    client=Client();original=client.complete
    def fail_later(prompt,**kwargs):
        if len(client.calls)==2: client.calls.append((prompt,kwargs['system_prompt']));raise ProviderUnavailableError('offline')
        return original(prompt,**kwargs)
    client.complete=fail_later
    p=AdvancedPipelineService({},completion_client=client);p.max_cues_per_request=2
    with pytest.raises(AgentNeedsAttention):p.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    assert state['summary']['ready']==2 and next(tmp_path.glob('semantic-*/draft.srt')).exists()
    client.complete=original
    fresh=AdvancedPipelineService({},completion_client=client);fresh.max_cues_per_request=2
    result=fresh.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    assert result.completion_requests==1
    assert [u['unit_id'] for u in json.loads(client.calls[-1][0])['units']]==[3,4]


def test_failed_review_refresh_preserves_previous_ready_translation(tmp_path):
    client=Client()
    config={'translation':{'quality_review':True}}
    AdvancedPipelineService(config,completion_client=client).translate(
        source(),content_profile='general',checkpoint_dir=tmp_path)
    path=next(tmp_path.glob('semantic-*/state.json'))
    state=json.loads(path.read_text(encoding='utf8'))
    state.pop('review_version')
    path.write_text(json.dumps(state,ensure_ascii=False),encoding='utf8')

    client.offline=True
    pipeline=AdvancedPipelineService(config,completion_client=client)
    result=pipeline.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    saved=json.loads(path.read_text(encoding='utf8'))

    assert len(result.segments)==4
    assert saved['summary']['ready']==4
    assert all(entry['issue']!='重点核对未完成，保留已有译文' for entry in saved['entries'])


def test_invalid_review_batch_is_recursively_split_without_losing_siblings(tmp_path):
    client=Client()
    original=client.complete
    def reject_large_review(prompt,**kwargs):
        request=json.loads(prompt) if 'ASR transcript' not in kwargs['system_prompt'] else None
        if request and request.get('task')=='adjudicate_dialogue_units' and len(request['units'])>1:
            client.calls.append((prompt,kwargs['system_prompt']))
            return CompletionResponse('{"units":[]}','test','real-model-name',finish_reason='stop')
        return original(prompt,**kwargs)
    client.complete=reject_large_review
    pipeline=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    pipeline.translate(source(),content_profile='general',checkpoint_dir=tmp_path)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    assert all(entry['reviewed'] for entry in state['entries'])
    assert state['summary']['ready']==4
