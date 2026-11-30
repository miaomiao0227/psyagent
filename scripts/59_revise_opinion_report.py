"""Two explicit follow-up calls; original draft and ledger remain immutable."""
import json,sys,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT
from psyagent.storage import Store,Job,Report,digest,payload_hash,now
from psyagent.opinion_workflow import Session,check_narrative
from psyagent.opinion_case import run_opinion_case
from psyagent.opinion_report import render,export_pdf
from psyagent.evidence_workbench import dump

if __name__=='__main__':
    topic='日本核污染水排海正式开始';parent='7579cc63-4ae9-427f-8b20-b40413b3c5c4'
    store=Store();identity=str(uuid.uuid4());out=PROJECT_ROOT/'runs/platform/jobs'/identity/'graph'
    old=json.loads((PROJECT_ROOT/'runs/platform/jobs'/parent/'graph/result.json').read_text(encoding='utf-8'))
    with store.Session.begin() as s:s.add(Job(id=identity,event_id=digest(topic),state='running',mode='real_llm_opinion_report',created_at=now()))
    try:
        result=run_opinion_case(topic,out,store)
        packet=json.loads((out/'input_packet.json').read_text(encoding='utf-8'))
        session=Session(out/'api',max_calls=2,max_total_tokens=20000)
        narrative=session.ask('综合报告员',{**packet,'prior_review':old['semantic_review'],
            'instruction':'按本轮证据重新写完整报告，不复用旧聚类数值。明确情感对象与历史标注可靠性未经独立复核；主题簇不直接等于立场；代表评论仅供阅读定位。区分观察、解释与待核实事项。'},max_tokens=3500)
        review=session.ask('独立核查员',{**packet,'draft':narrative},max_tokens=1800)
        result.update({'narrative':narrative,'semantic_review':review,'mode':'real_llm_revision',
            'strategy':'collaborative_with_explicit_followup','validation':check_narrative(narrative,packet['evidence']),
            'parent_job_id':parent,'parent_payload_sha256':payload_hash(old),
            'trace':old['trace']+[{'node':'manual_revision','at':now()},{'node':'semantic_recheck','at':now()}]})
        result['claims']=[{'id':f'interpretation_{i}_{j}','text':p['text'],'kind':'interpretation','uncertainty':True,'evidence_ids':p['evidence_ids']} for i,s in enumerate(narrative['sections']) for j,p in enumerate(s['paragraphs'])]
        dump(out/'result.json',result);(out/'index.html').write_text(render(result,out/'wordcloud.png'),encoding='utf-8')
        export_pdf(result,out/'wordcloud.png',out/'report.pdf')
        with store.Session.begin() as s:
            s.add(Report(id=str(uuid.uuid4()),job_id=identity,version=1,state='draft',payload=result,sha256=payload_hash(result),created_at=now()))
            job=s.get(Job,identity);job.state='awaiting_review';job.corpus_sha256=result['corpus_sha256']
        dump(PROJECT_ROOT/'runs/report_v3/latest_report.json',{'job_id':identity,'parent_job_id':parent,'directory':str(out)})
        print(json.dumps({'job_id':identity,'validation':result['validation'],'semantic_review':review,'out':str(out)},ensure_ascii=False),flush=True)
    except Exception as exc:
        with store.Session.begin() as s:
            job=s.get(Job,identity);job.state='failed';job.error=type(exc).__name__+': '+str(exc)[:400]
        raise
