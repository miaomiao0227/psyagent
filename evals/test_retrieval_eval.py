"""Synthetic test-only fixtures. Never populate data/eval or production results."""
import copy
import csv
import json
from pathlib import Path
import pytest
from evals.run_retrieval_eval import (Retriever, aggregate, assert_denominator,
    candidate_pool, evaluate, main, score_ranking, audit_sample, chinese_bigrams, write_outputs)
from evals.validate_inputs import (validate_inputs, DuplicateQidError, DuplicateChunkError,
    UnknownGoldError, MissingEventIdError, UnknownEventError, GoldEventMismatchError,
    InvalidDecisionError, MissingFinalGoldError, ConflictError, InputValidationError)


@pytest.fixture
def inputs(tmp_path):
    """Only these fixtures contain made-up text; all live-data paths remain untouched."""
    corpus=[{'chunk_id':'a','event_id':'e1','date':'2026-03-11','text':'补贴补贴 发放通知'},
            {'chunk_id':'b','event_id':'e1','date':'2026-03-12','text':'审核办理 公示结果'},
            {'chunk_id':'c','event_id':'e2','date':'2026-03-13','text':'补贴 发放情况'},
            {'chunk_id':'d','event_id':'e2','date':'2026-03-14','text':'公众质疑 公示结果'}]
    queries=[{'qid':'q1','event_id':'e1','query':'补贴','gold':['a']},
             {'qid':'q2','event_id':'e1','query':'绝无此完整子串','gold':['b']}]
    annotations=[{'qid':q['qid'],'annotator':'test-only','decision':'approved','note':''} for q in queries]
    def write(c=corpus,q=queries,a=annotations,mapping=None):
        paths=[]
        for name,rows in [('corpus',c),('queries',q),('annotations',a)]:
            path=tmp_path/(name+'.jsonl')
            path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
            paths.append(path)
        if mapping is not None:
            path=tmp_path/'query_events.json'; path.write_text(json.dumps(mapping),encoding='utf-8')
            return paths,path
        return paths
    return corpus,queries,annotations,write,tmp_path


def test_denominator_and_misses():
    rows=[{'hit':1,'rr':1.},{'hit':0,'rr':0.}]
    result=aggregate(rows)
    assert result['n_queries_approved']==result['mrr_denominator']==2
    assert result['mrr_at_k']==result['recall_at_k']==.5
    assert_denominator({**result,'setting':'same-event','retriever':'keyword'})
    with pytest.raises(RuntimeError):
        assert_denominator({**result,'mrr_denominator':1,'setting':'same-event','retriever':'keyword'})


def test_no_hit_is_zero_and_rank_is_truncated():
    assert score_ranking(['z'],[('a',9)],3)=={'top_k_ids':['a'],'first_relevant_rank':None,'hit':0,'rr':0.}
    assert score_ranking(['b'],[('a',9),('b',8)],1)['rr']==0
    assert score_ranking(['a','b'],[('a',9)],1)['hit']==1  # query hit, not half of gold


def test_cross_event_excludes_own_event(inputs):
    corpus,queries,_,_,_=inputs
    query={**queries[0],'mode':'cross-event'}
    pool=candidate_pool(corpus,query)
    assert {c['chunk_id'] for c in pool}=={'c','d'}
    assert all(c['event_id']!=query['event_id'] for c in pool)
    assert Retriever('keyword').rank('补贴',pool)==[('c',1)]
    assert set(cid for cid,_ in Retriever('bm25').rank('补贴',pool))<= {'c','d'}


def test_keyword_literal_count_not_token_overlap(inputs):
    corpus,*_=inputs
    assert Retriever('keyword').rank('补贴',corpus)==[('a',2),('c',1)]
    assert Retriever('keyword').rank('补贴发放',corpus)==[]


@pytest.mark.parametrize('decision',['Approved','approve','PASS','ok','true','1',True,1,None])
def test_invalid_decisions_are_exact_and_located(inputs,decision):
    c,q,a,write,_=inputs; a=copy.deepcopy(a); a[0]['decision']=decision
    paths=write(a=a)
    with pytest.raises(InvalidDecisionError) as exc: validate_inputs(*paths,setting='same-event')
    assert 'annotations.jsonl:1' in str(exc.value) and 'qid=q1' in str(exc.value) and repr(decision) in str(exc.value)


def test_missing_event_not_inferred_from_gold(inputs):
    c,q,a,write,_=inputs; q=copy.deepcopy(q); del q[0]['event_id']
    with pytest.raises(MissingEventIdError) as exc: validate_inputs(*write(q=q),setting='same-event')
    assert 'queries.jsonl:1' in str(exc.value) and 'qid=q1' in str(exc.value)


def test_inline_event_wins_and_mapping_is_validated(inputs):
    c,q,a,write,_=inputs
    paths,mapping=write(mapping={'q1':'e2'})
    report=validate_inputs(*paths,setting='same-event',query_events=mapping)
    assert report['queries'][0]['event_id']=='e1'
    q=copy.deepcopy(q); del q[0]['event_id']
    paths,mapping=write(q=q,mapping={'q1':'e1'})
    assert validate_inputs(*paths,setting='same-event',query_events=mapping)['queries'][0]['event_id_source']=='mapping'
    paths,mapping=write(mapping={'q1':'unknown'})
    with pytest.raises(UnknownEventError): validate_inputs(*paths,setting='same-event',query_events=mapping)
    paths,mapping=write(mapping={'unknown_q':'e1'})
    with pytest.raises(InputValidationError): validate_inputs(*paths,setting='same-event',query_events=mapping)


@pytest.mark.parametrize('kind,error',[('qid',DuplicateQidError),('chunk',DuplicateChunkError),('unknown_gold',UnknownGoldError)])
def test_identifiers_and_unknown_gold(inputs,kind,error):
    c,q,a,write,_=inputs; c=copy.deepcopy(c); q=copy.deepcopy(q)
    if kind=='qid': q.append(q[0])
    elif kind=='chunk': c.append(c[0])
    else: q[0]['gold']=['missing']
    with pytest.raises(error) as exc: validate_inputs(*write(c=c,q=q),setting='same-event')
    assert '.jsonl:' in str(exc.value) and 'qid=' in str(exc.value)


def test_revision_overrides_and_conflicts_do_not_union(inputs):
    c,q,a,write,_=inputs; a=copy.deepcopy(a)
    a.extend([{'qid':'q1','annotator':'reviewer','decision':'revised','final_gold':['b']},
              {'qid':'q1','annotator':'arbiter','decision':'revised','final_gold':['b']}])
    assert validate_inputs(*write(a=a),setting='same-event')['queries'][0]['gold']==['b']
    a[-1]['final_gold']=['a']
    with pytest.raises(ConflictError) as exc: validate_inputs(*write(a=a),setting='same-event')
    assert 'annotations.jsonl:3' in str(exc.value) and 'annotations.jsonl:4' in str(exc.value)


def test_approved_conflict_and_missing_final_gold(inputs):
    c,q,a,write,_=inputs; a=copy.deepcopy(a)
    a.append({'qid':'q1','annotator':'second','decision':'approved','gold':['b']})
    with pytest.raises(ConflictError): validate_inputs(*write(a=a),setting='same-event')
    a[-1]={'qid':'q1','annotator':'second','decision':'revised'}
    with pytest.raises(MissingFinalGoldError): validate_inputs(*write(a=a),setting='same-event')


def test_exclusions_and_denominator_counts(inputs):
    c,q,a,write,_=inputs; q=copy.deepcopy(q); a=copy.deepcopy(a)
    a[0]['decision']='pending'
    report=validate_inputs(*write(a=a),setting='same-event')
    assert report['counts']['n_excluded_no_annotation']==1
    assert report['counts']['n_queries_approved']==1
    q[1]['gold']=[]
    report=validate_inputs(*write(q=q,a=a),setting='same-event')
    assert report['counts']['n_excluded_no_gold_for_setting']==1
    assert report['counts']['n_queries_approved']==0


def test_setting_gold_override_and_cross_exclusion(inputs):
    c,q,a,write,_=inputs; q=copy.deepcopy(q)
    q[0]['gold_by_setting']={'cross-event':['c']}
    report=validate_inputs(*write(q=q),setting='cross-event')
    assert report['queries'][0]['gold']==['c']
    assert report['counts']['n_excluded_gold_event_mismatch']==1
    assert report['counts']['n_queries_approved']==1
    q[0]['gold']=['a','c']; q[0].pop('gold_by_setting')
    report=validate_inputs(*write(q=q),setting='cross-event')
    assert report['counts']['n_excluded_gold_event_mismatch']==2  # whole query, never trim gold
    with pytest.raises(GoldEventMismatchError) as exc: validate_inputs(*write(q=q),setting='same-event')
    assert 'qid=q1' in str(exc.value) and 'chunk_id=c' in str(exc.value)


def test_mode_is_assertion_not_selection(inputs):
    c,q,a,write,_=inputs; q=copy.deepcopy(q); q[0]['mode']='cross-event'
    with pytest.raises(InputValidationError): validate_inputs(*write(q=q),setting='same-event')


def test_full_pipeline_outputs_and_audit(inputs,capsys):
    c,q,a,write,tmp=inputs; paths=write(); out=tmp/'results'
    args=['--corpus',str(paths[0]),'--queries',str(paths[1]),'--annotations',str(paths[2]),
          '--setting','same-event','--k','1','--seed','7','--bootstrap-samples','100','--audit','--output-dir',str(out)]
    assert main(args)==0
    payload=json.loads((out/'retrieval_metrics.json').read_text(encoding='utf-8'))
    keyword=next(m for m in payload['metrics'] if m['retriever']=='keyword')
    assert keyword['n_queries_approved']==keyword['mrr_denominator']==2
    assert keyword['recall_at_k']==keyword['mrr_at_k']==.5
    assert len(json.loads((out/'retrieval_diagnostics.json').read_text())['same-event']['random_recall_simulations'])==1000
    with (out/'per_query.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==4 and len({(r['qid'],r['retriever']) for r in rows})==4
    text=capsys.readouterr().out
    assert '[PASS]' in text and 'QUERY:' in text and 'GOLD' in text and 'TOP-3' in text
    assert main(args)==2  # no implicit overwrite/mixing


def test_high_recall_warning_and_random_baseline(inputs,capsys):
    c,q,*_=inputs
    q=[{**q[0],'mode':'same-event'}]
    metrics,_,_,_=evaluate(c,q,k=2,seed=3,bootstrap_iterations=20)
    assert metrics[0]['recall_random_baseline']==metrics[0]['recall_random_p95']==1
    assert '候选池过小或 gold 标注过宽' in capsys.readouterr().out


def test_missing_files_no_output(tmp_path):
    out=tmp_path/'no_results'
    assert main(['--corpus',str(tmp_path/'missing.jsonl'),'--setting','same-event','--output-dir',str(out)])==2
    assert not out.exists()


def test_empty_token_query_keeps_miss_in_denominator(inputs):
    c,*_=inputs
    assert Retriever('bm25').rank('unseen_ascii_query',c)==[]


def test_tokenizer_is_jieba_then_within_token_bigrams(monkeypatch):
    import jieba
    monkeypatch.setattr(jieba,'lcut',lambda text,HMM: ['中国人','民','AB','补贴'])
    assert chinese_bigrams('ignored')==['中国','国人','补贴']


def test_output_gate_compares_independent_validator_denominator(tmp_path):
    out=tmp_path/'not_created'
    metric={'setting':'same-event','retriever':'keyword','n_queries':1,'n_queries_approved':1,'mrr_denominator':1}
    with pytest.raises(RuntimeError):
        write_outputs(out,[metric],[],{},{},{'counts':{'n_queries_approved':2}})
    assert not out.exists()


def test_cross_end_to_end_excluded_query_not_scored(inputs):
    c,q,a,write,tmp=inputs; q=copy.deepcopy(q); q[0]['gold_by_setting']={'cross-event':['c']}
    paths=write(q=q); out=tmp/'cross'
    assert main(['--corpus',str(paths[0]),'--queries',str(paths[1]),'--annotations',str(paths[2]),
        '--setting','cross-event','--k','1','--seed','7','--bootstrap-samples','20','--output-dir',str(out)])==0
    payload=json.loads((out/'retrieval_metrics.json').read_text(encoding='utf-8'))
    assert payload['validation']['counts']['n_excluded_gold_event_mismatch']==1
    assert payload['validation']['counts']['n_queries_total']==2
    for metric in payload['metrics']:
        assert metric['mrr_denominator']==metric['n_queries_approved']==1
    with (out/'per_query.csv').open(encoding='utf-8-sig') as f:
        assert {row['qid'] for row in csv.DictReader(f)}=={'q1'}


def test_all_excluded_creates_no_metrics(inputs):
    c,q,a,write,tmp=inputs; paths=write()
    out=tmp/'empty_cross'
    assert main(['--corpus',str(paths[0]),'--queries',str(paths[1]),'--annotations',str(paths[2]),
                 '--setting','cross-event','--output-dir',str(out)])==2
    assert not out.exists()


def test_nullable_note_and_unknown_inline_event(inputs):
    c,q,a,write,tmp=inputs; a=copy.deepcopy(a); a[0]['note']=None
    assert validate_inputs(*write(a=a),setting='same-event')['counts']['n_queries_approved']==2
    q=copy.deepcopy(q); q[0]['event_id']='absent'
    with pytest.raises(UnknownEventError) as exc: validate_inputs(*write(q=q),setting='same-event')
    assert 'queries.jsonl:1' in str(exc.value) and 'qid=q1' in str(exc.value)


def test_bm25_no_shared_terms_is_a_miss(inputs):
    c,*_=inputs
    assert Retriever('bm25').rank('宇宙航行',c)==[]
