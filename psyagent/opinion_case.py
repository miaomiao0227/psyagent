"""Assemble comment analytics, retrieved sources and a real research graph."""
import hashlib,json,shutil,time
from pathlib import Path
from .config import PROJECT_ROOT
from .evidence_workbench import dump,EvidenceRetriever
from .demo import run_workflow
from .opinion_workflow import research_report,check_narrative
from .opinion_report import render,export_pdf

def analysis_dir(topic):return PROJECT_ROOT/'runs/report_v3/cases'/hashlib.sha256(topic.encode()).hexdigest()[:12]

def make_packet(analysis,store,corpus_path):
    store.export_corpus(analysis['topic'],corpus_path)
    retriever=EvidenceRetriever(corpus=corpus_path)
    as_of=max((d['date'] for d in analysis['daily']),default='')
    hits=retriever.search(analysis['topic']+' 事件经过 官方回应 公开通报',analysis['topic'],as_of=as_of,top_k=5)
    evidence=[{**e,'source':'historical_comment_analytics'} for e in analysis['evidence']]
    for i,hit in enumerate(hits):
        evidence.append({'id':'public_source_'+str(i),'text':hit['text'],
            'source':hit.get('url',''),'title':hit.get('title',''),'published_at':hit.get('published_at')})
    return {'topic':analysis['topic'],'evidence':evidence,
        'instruction':'分析采样评论，不推断全网民意。建议须区分观察事实、解释和待验证事项；不将负面情绪等同于事件风险。'},hits

def run_opinion_case(topic,out,store,session=None,strategy='collaborative',cancelled=None,comment_source='prepared'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    trace_path=out/'trace.jsonl';trace_path.write_text('',encoding='utf-8')
    recorded=[]
    def progress(event):
        recorded.append(event)
        with trace_path.open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
    root=analysis_dir(topic)
    if comment_source in ('live_capture','douyin','kuaishou'):
        from .incremental_report import prepare_capture
        root=out/'capture_analysis'
        analysis=prepare_capture(topic,store,root,source=comment_source)
    elif comment_source=='prepared':
        analysis=json.loads((root/'analysis.json').read_text(encoding='utf-8'))
    else:raise ValueError('unknown comment source')
    source=root/'analysis.json'
    dump(out/'analysis_snapshot.json',analysis)
    progress({'node':'load_comments','at':time.time(),'n_comments':analysis['n_comments']})
    packet,hits=make_packet(analysis,store,out/'evidence_snapshot.json')
    dump(out/'input_packet.json',packet)
    progress({'node':'retrieve_evidence','at':time.time(),'evidence_count':len(packet['evidence'])})
    if cancelled and cancelled():raise InterruptedError('cancelled before research')
    if session:
        session.cancelled=cancelled
        research=research_report(packet,session,strategy=strategy,max_tokens=3500,on_step=progress)
    else:
        from .descriptive_report import build_narrative
        narrative=build_narrative(analysis,packet)
        progress({'node':'report_writer','at':time.time(),'mode':'local_descriptive_analytics'})
        validation=check_narrative(narrative,packet['evidence'])
        if not validation['passed']:raise ValueError('descriptive report citation gate failed')
        progress({'node':'citation_check','at':time.time(),'passed':True})
        research={'narrative':narrative,'semantic_review':None,'trace':[],
            'strategy':'descriptive_analytics','mode':'local_descriptive_analytics','validation':validation}
    if cancelled and cancelled():raise InterruptedError('cancelled after research')
    # Keep legacy typed outputs for the existing dashboard; prediction is not requested.
    from .data import MeasurementView
    from .tools import registry
    outputs={}
    if comment_source=='prepared':
        view=MeasurementView()
        for tool in ['get_event_profile','analyze_temporal','analyze_geography']:
            outputs[tool]=registry.call(tool,view,{'topic':topic}).to_dict()
    if comment_source in ('live_capture','douyin','kuaishou'):
        days=[d['date'] for d in analysis['daily']]
        outputs['get_event_profile']={'ok':True,'data':{'topic':topic,'n_comments':analysis['n_comments'],'t_start':min(days) if days else None,'t_end':max(days) if days else None,'scope':'selected live capture batch'}}
        outputs['analyze_temporal']={'ok':True,'data':{'series_sampled':analysis['daily'],'scope':'selected live capture batch'}}
        outputs['analyze_geography']={'ok':True,'data':{'top_provinces':[],'scope':'capture batch has no verified province distribution'}}
    evidence=[{**e,'kind':'public_source' if e['id'].startswith('public_source') else 'comment_statistic','payload':{'text':e['text']}} for e in packet['evidence']]
    claims=[{'id':f'interpretation_{i}_{j}','text':p['text'],'kind':'interpretation','uncertainty':True,'evidence_ids':p['evidence_ids']}
        for i,s in enumerate(research['narrative'].get('sections',[])) for j,p in enumerate(s.get('paragraphs',[]))]
    value={'topic':topic,'analysis':analysis,**research,'result':{'outputs':outputs},'evidence':evidence,'claims':claims,
        'status':'awaiting_human_review','analysis_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'corpus_sha256':hashlib.sha256((out/'evidence_snapshot.json').read_bytes()).hexdigest(),
        'retrieval':{'method':'BGE + BM25 RRF','hits':[{'id':h['chunk_id'],'doc_id':h['doc_id'],'score':h['score']} for h in hits]}}
    value['trace']=list(recorded)
    dump(out/'result.json',value)
    shutil.copyfile(root/'wordcloud.png',out/'wordcloud.png')
    shutil.copyfile(root/'word_frequencies.csv',out/'word_frequencies.csv')
    (out/'index.html').write_text(render(value,out/'wordcloud.png'),encoding='utf-8')
    export_pdf(value,out/'wordcloud.png',out/'report.pdf')
    progress({'node':'report_ready','at':time.time(),'sections':len(value['narrative']['sections'])})
    value['trace']=list(recorded)
    dump(out/'result.json',value)
    return value

