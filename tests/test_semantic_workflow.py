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


def test_structured_review_contract_is_validated_and_keeps_legacy_responses_compatible():
    units=reconstruct_dialogue_units(source(1)['cues'])
    reviewed=parse_semantic_translation(json.dumps({'units':[{
        'unit_id':1,'text':'可以。','uncertain':'','verdict':'accept',
        'quality_score':96,'problems':['初稿语序生硬'],
    }]}),units,review=True)
    assert reviewed[1]['verdict']=='accept'
    assert reviewed[1]['quality_score']==96
    legacy=parse_semantic_translation(json.dumps({'units':[{
        'unit_id':1,'text':'可以。','uncertain':''
    }]}),units,review=True)
    assert legacy[1]['verdict']=='accept'
    with pytest.raises(ValueError):
        parse_semantic_translation(json.dumps({'units':[{
            'unit_id':1,'text':'可以。','verdict':'revise','quality_score':True
        }]}),units,review=True)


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
    assert not any(call.get('task')=='refine_dialogue_units' for call in calls)


class RefinementClient:
    def __init__(self, interrupt_round=None):
        self.calls=[]
        self.interrupt_round=interrupt_round

    def complete(self,prompt,**kwargs):
        if 'ASR transcript' in kwargs['system_prompt']:
            self.calls.append({'task':'context'})
            return CompletionResponse('{"summary":"会话","terms":[]}','test','quality-model',finish_reason='stop')
        request=json.loads(prompt)
        self.calls.append(request)
        round_no=request.get('review_round',0)
        if request['task']=='refine_dialogue_units' and round_no==self.interrupt_round:
            raise TranslationInterrupted('pause between refinement rounds')
        rows=[]
        for unit in request['units']:
            uid=unit['unit_id']
            if request['task']=='translate_dialogue_units':
                rows.append({'unit_id':uid,'text':f'草稿 {uid}。','uncertain':''})
            elif request['task']=='adjudicate_dialogue_units':
                rows.append({
                    'unit_id':uid,'text':f'草稿 {uid}。' if uid==1 else '第一版改写。','uncertain':'',
                    'verdict':'accept' if uid==1 else 'revise','quality_score':96 if uid==1 else 68,
                    'problems':[] if uid==1 else ['语气仍然生硬'],
                })
            elif round_no==1:
                rows.append({'unit_id':uid,'text':'第二版改写。','uncertain':'','verdict':'revise',
                             'quality_score':82,'problems':['上下文衔接仍可改善']})
            else:
                rows.append({'unit_id':uid,'text':'符合上下文的最终译文。','uncertain':'','verdict':'accept',
                             'quality_score':97,'problems':[]})
        return CompletionResponse(json.dumps({'units':rows},ensure_ascii=False),'test','quality-model',finish_reason='stop')


def test_only_rejected_units_enter_bounded_multi_round_refinement(tmp_path):
    client=RefinementClient()
    pipeline=AdvancedPipelineService({'translation':{
        'quality_review':True,'auto_refine_max_rounds':2,'auto_refine_max_units':8,
    }},completion_client=client)
    result=pipeline.translate(source(2),content_profile='general',checkpoint_dir=tmp_path)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    entries={entry['source']['id']:entry for entry in state['entries']}

    assert result.completion_requests==5
    assert entries[1]['text']=='草稿 1。'
    assert entries[1]['stop_reason']=='accepted_initial'
    assert entries[1]['refinement_rounds']==0
    assert entries[2]['text']=='符合上下文的最终译文。'
    assert entries[2]['stop_reason']=='accepted_after_refinement'
    assert entries[2]['refinement_rounds']==2
    assert [item['round'] for item in state['history']['2']]==[0,1,2]
    assert pipeline.agent_summary['accepted_count']==2
    assert pipeline.agent_summary['polished_count']==1
    assert pipeline.agent_summary['warning_count']==0


def test_refinement_resume_continues_from_saved_round(tmp_path):
    client=RefinementClient(interrupt_round=2)
    config={'translation':{
        'quality_review':True,'auto_refine_max_rounds':2,'auto_refine_max_units':8,
    }}
    with pytest.raises(TranslationInterrupted):
        AdvancedPipelineService(config,completion_client=client).translate(
            source(2),content_profile='general',checkpoint_dir=tmp_path)
    path=next(tmp_path.glob('semantic-*/state.json'))
    interrupted=json.loads(path.read_text(encoding='utf8'))
    assert interrupted['entries'][1]['refinement_rounds']==1

    call_count=len(client.calls)
    client.interrupt_round=None
    result=AdvancedPipelineService(config,completion_client=client).translate(
        source(2),content_profile='general',checkpoint_dir=tmp_path)
    resumed=client.calls[call_count:]
    assert result.completion_requests==1
    assert [call.get('review_round') for call in resumed]==[2]


def test_unchanged_refinement_stops_without_spending_remaining_rounds(tmp_path):
    class NoChangeClient(RefinementClient):
        def complete(self,prompt,**kwargs):
            if 'ASR transcript' in kwargs['system_prompt']:
                return super().complete(prompt,**kwargs)
            request=json.loads(prompt)
            if request.get('task')=='refine_dialogue_units':
                self.calls.append(request)
                rows=[{'unit_id':unit['unit_id'],'text':'第一版改写。','uncertain':'',
                       'verdict':'revise','quality_score':68,'problems':['仍不够自然']}
                      for unit in request['units']]
                return CompletionResponse(json.dumps({'units':rows},ensure_ascii=False),'test','quality-model',finish_reason='stop')
            return super().complete(prompt,**kwargs)

    client=NoChangeClient()
    pipeline=AdvancedPipelineService({'translation':{
        'quality_review':True,'auto_refine_max_rounds':4,'auto_refine_max_units':8,
    }},completion_client=client)
    pipeline.translate(source(2),content_profile='general',checkpoint_dir=tmp_path)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    entry=state['entries'][1]
    refinement_calls=[call for call in client.calls if call.get('task')=='refine_dialogue_units']
    assert len(refinement_calls)==1
    assert entry['stop_reason']=='no_change'
    assert entry['refinement_rounds']==1
    assert pipeline.agent_summary['warning_count']==1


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


def test_source_uncertainty_is_preserved_while_publish_blocking_kana_is_refined(tmp_path):
    class KanaClient:
        def __init__(self): self.calls=[]
        def complete(self,prompt,**kwargs):
            if 'ASR transcript' in kwargs['system_prompt']:
                return CompletionResponse('{"summary":"会话","terms":[]}','test','quality-model',finish_reason='stop')
            request=json.loads(prompt);self.calls.append(request)
            if request['task']=='translate_dialogue_units':
                row={'unit_id':1,'text':'ひなこ。','uncertain':'姓名听写不确定'}
            elif request['task']=='adjudicate_dialogue_units':
                row={'unit_id':1,'text':'ひなこ。','uncertain':'姓名听写不确定','verdict':'source_uncertain',
                     'quality_score':60,'problems':['残留日语假名']}
            else:
                row={'unit_id':1,'text':'日菜子。','uncertain':'','verdict':'accept',
                     'quality_score':92,'problems':[]}
            return CompletionResponse(json.dumps({'units':[row]},ensure_ascii=False),'test','quality-model',finish_reason='stop')

    client=KanaClient()
    pipeline=AdvancedPipelineService({'translation':{'quality_review':True}},completion_client=client)
    result=pipeline.translate(source(1),content_profile='general',checkpoint_dir=tmp_path)
    state=json.loads(next(tmp_path.glob('semantic-*/state.json')).read_text(encoding='utf8'))
    entry=state['entries'][0]
    assert result.segments[0].text=='日菜子。'
    assert entry['verdict']=='source_uncertain'
    assert entry['issue']=='姓名听写不确定'
    assert entry['stop_reason']=='source_uncertain'
    assert entry['refinement_rounds']==1
    assert pipeline.agent_summary['warning_count']==1
    assert [call.get('task') for call in client.calls]==[
        'translate_dialogue_units','adjudicate_dialogue_units','refine_dialogue_units'
    ]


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
