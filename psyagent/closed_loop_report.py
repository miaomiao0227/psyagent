"""Bounded evidence-driven report revision. Approval never substitutes for human review."""
from .execution_harness import Harness,digest
from .claim_packets import prepare,classify_packet
from .opinion_workflow import check_narrative

def run_revision(report,critic,writer,journal,*,task,repeat=0,max_repairs=1,researcher=None,writer_identity='fixture_or_unspecified'):
    if not 0<=max_repairs<=2 or not getattr(critic,'identity',None):raise ValueError('bounded repair and versioned critic required')
    h=Harness(journal,{'task':task,'config':'critic-driven-revision','repeat':repeat,'version':'closed-loop-v1','input':digest(report),'critic':critic.identity,'max_repairs':max_repairs,'writer':writer_identity})
    narrative=report['narrative'];history=[];trace=[]
    for cycle in range(max_repairs+1):
        context={**report,'narrative':narrative}
        def audit():
            packets=prepare(context);findings=[]
            for packet in packets:
                result=classify_packet(packet,critic)
                findings.append({'id':packet['id'],'claim':packet['claim'],'section':packet['section'],'paragraph':packet['paragraph'],'evidence_ids':[e['id'] for e in packet['evidence']],**result})
            facts=[f for f in findings if f['status']!='advisory_review']
            schema=check_narrative(narrative,report['evidence'])
            approved=bool(facts) and schema['passed'] and all(f['status']=='completed' and f['prediction']=='supported' for f in facts)
            issues=[{'target':'writer' if f.get('prediction') in ('contradicted','invalid_reference') else 'source','text':f['claim'],'reason':f.get('prediction') or f['status'],'location':[f['section'],f['paragraph']]} for f in facts if f['status']!='completed' or f['prediction']!='supported']
            return {'approved':approved,'issues':issues,'findings':findings,'schema':schema}
        review=h.step('audit:'+str(cycle),{'narrative':narrative,'evidence':report['evidence']},audit)
        history.append({'cycle':cycle,'narrative':narrative,'review':review});trace.append({'node':'finetuned_critic','cycle':cycle,'approved':review['approved']})
        if review['approved'] or cycle==max_repairs:break
        packet={'topic':report['topic'],'evidence':report['evidence'],'analysis_scope':report['analysis']['scope'],'draft':narrative,'issues':review['issues'],'instruction':'只修正有问题的结论。不得改写工具统计，不新增事实，不用删除全部事实骗过核查。证据不足则明确待核实；建议与事实分开。输出完整summary和sections，每段必须引用现有evidence_ids。'}
        if researcher is not None and any(i['target']=='source' for i in review['issues']):
            notes=h.step('source_review:'+str(cycle),packet,lambda:researcher(packet))
            packet={**packet,'source_review':notes}
            trace.append({'node':'source_researcher','cycle':cycle})
        narrative=h.step('revision:'+str(cycle),packet,lambda:writer(packet))
        if not isinstance(narrative,dict):raise ValueError('writer must return JSON object')
        trace.append({'node':'targeted_revision','cycle':cycle,'targets':sorted({i['target'] for i in review['issues']})})
    return {'topic':report['topic'],'status':'awaiting_human_review' if review['approved'] else 'needs_revision','narrative':narrative,'history':history,'trace':trace,'thread_id':h.thread_id,'n_repairs':len(history)-1,'source_report_sha256':digest(report),'critic_identity':critic.identity,'journal':h.snapshot(),'evaluation_note':'model feedback and transition evidence only; not independent semantic ground truth'}
