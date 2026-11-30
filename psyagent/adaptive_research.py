"""Opt-in evidence workflow with durable independent roles and bounded repair."""
from concurrent.futures import ThreadPoolExecutor
from .execution_harness import Harness,digest
from .opinion_workflow import check_narrative

def run(packet,session,path,*,task,repeat,strategy='adaptive',max_repairs=1,critic=None):
    if strategy not in ('single','fixed','adaptive'):raise ValueError('unknown strategy')
    if not isinstance(repeat,int) or repeat<0 or not 0<=max_repairs<=2:raise ValueError('invalid repeat or repair bound')
    ids=[e['id'] for e in packet['evidence']]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate evidence ids')
    if critic is not None and not getattr(critic,'identity',None):raise ValueError('critic version identity required')
    h=Harness(path,{'task':task,'config':strategy,'repeat':repeat,'version':'adaptive-v1','packet':digest(packet),'max_repairs':max_repairs,'critic':getattr(critic,'identity','external_llm')})
    def ask(key,role,body,contract=None):
        return h.step(key,{'role':role,'body':body,'contract':contract},lambda:session.ask(role,body,max_tokens=1800,repeat_id=repeat,contract=contract))
    roles=['评论与情绪研究员','背景与反证研究员'] if strategy!='single' else []
    plan={'roles':roles,'completion':'schema_valid_and_critic_approved','max_repairs':max_repairs,'planner':'deterministic evidence workflow'}
    h.step('plan',packet,lambda:plan)
    # Session ledger is mutable: serialize LLM requests; independent inputs, no cross-role conclusions.
    research={role:ask('research:'+role,role,packet) for role in roles}
    narrative=ask('write','综合报告员',{**packet,'research':research})
    reviews=[]
    for cycle in range(max_repairs+1):
        validation=check_narrative(narrative,packet['evidence'])
        if critic is not None:
            from .finetuned_critic import audit_paragraphs
            review=h.step('local_critic:'+str(cycle),{'narrative':narrative,'evidence':packet['evidence']},lambda:audit_paragraphs(narrative,packet['evidence'],critic.classify))
        else:review=ask('critic:'+str(cycle),'独立核查员',{**packet,'draft':narrative,'validation':validation},
            '仅输出 {"approved":布尔值,"issues":[{"target":"writer或comment或source","text":"问题"}]}') if strategy!='single' else {'approved':True,'issues':[]}
        issues=review.get('issues');approved=validation['passed'] and review.get('approved') is True and issues==[]
        reviews.append({'cycle':cycle,'validation':validation,'review':review})
        if approved or strategy!='adaptive' or cycle==max_repairs:break
        targets=set()
        if isinstance(issues,list):
            targets={i.get('target') for i in issues if isinstance(i,dict)}
        for target,role in [('comment','评论与情绪研究员'),('source','背景与反证研究员')]:
            if target in targets:research[role]=ask('repair:'+str(cycle)+':'+target,role,{**packet,'issues':issues})
        narrative=ask('revise:'+str(cycle),'综合报告员',{**packet,'research':research,'draft':narrative,'issues':issues,'validation':validation})
    return {'narrative':narrative,'validation':validation,'semantic_review':review,'reviews':reviews,'strategy':strategy,
        'status':'awaiting_human_review' if approved else 'validation_failed','thread_id':h.thread_id,'journal':h.snapshot(),
        'mode':'real_llm' if session.__class__.__module__=='psyagent.opinion_workflow' else 'explicit_test_or_custom_session'}
