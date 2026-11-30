"""Render verified cloud feedback as versioned, unpublished business reports."""
from copy import deepcopy
from .opinion_workflow import check_narrative

def round_payload(source,case,index):
    history=case['history'][:index+1]
    if not history or index<0:raise ValueError('invalid feedback round')
    last=history[-1];narrative=deepcopy(last['narrative']);analysis=deepcopy(source['analysis']);evidence=deepcopy(source['evidence'])
    validation=check_narrative(narrative,evidence)
    issues=[str(i.get('reason','待核实'))+'：'+str(i.get('text','')) for i in last['review']['issues']]
    days=[d['date'] for d in analysis['daily']]
    outputs={'get_event_profile':{'ok':True,'data':{'topic':source['topic'],'n_comments':analysis['n_comments'],'t_start':min(days) if days else None,'t_end':max(days) if days else None,'scope':analysis['scope']}},'analyze_temporal':{'ok':True,'data':{'series_sampled':analysis['daily']}},'analyze_geography':{'ok':True,'data':{'top_provinces':[],'scope':'not included in frozen feedback input'}}}
    claims=[{'id':f'feedback_{index}_{i}_{j}','text':p['text'],'kind':'interpretation','evidence_ids':p['evidence_ids']} for i,s in enumerate(narrative.get('sections',[])) for j,p in enumerate(s.get('paragraphs',[]))]
    return {'topic':source['topic'],'analysis':analysis,'evidence':evidence,'narrative':narrative,'validation':validation,'claims':claims,'result':{'outputs':outputs},'semantic_review':{'approved':last['review']['approved'],'issues':issues},'feedback_loop':{'history':deepcopy(history),'status':'awaiting_human_review' if last['review']['approved'] else 'needs_revision','critic_identity':case['critic_identity'],'source_report_sha256':case['source_report_sha256'],'note':'实际模型反馈，非独立人工正确性判定；未自动发布'},'trace':deepcopy(case['trace'] if index else case['trace'][:1]),'mode':'real_llm_adapter_feedback','status':'awaiting_human_review' if last['review']['approved'] else 'needs_revision'}
