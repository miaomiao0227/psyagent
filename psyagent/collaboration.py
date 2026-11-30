"""Schema-constrained, budget-isolated single/self-review/collaborative prediction."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
from typing import TypedDict
from .config import LLMConfig
from .llm import LLMClient

os.environ['LANGSMITH_TRACING']='false'
os.environ['LANGCHAIN_TRACING_V2']='false'
os.environ['LANGGRAPH_STRICT_MSGPACK']='true'


class GroupState(TypedDict,total=False):
    packet:dict
    structure:dict
    counterevidence:dict
    draft:dict
    review:dict
    revised:bool
    status:str


def validate_prediction(obj,prior):
    if not isinstance(obj,dict) or not isinstance(obj.get('answer'),str) or not obj['answer']:
        raise ValueError('缺少answer')
    prediction=obj.get('prediction')
    if not isinstance(prediction,dict):
        raise ValueError('缺少prediction对象')
    value=prediction.get('neg_ratio')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('neg_ratio不是0～1有限数值')
    tier='high' if value>=prior['P75'] else 'low' if value<=prior['P25'] else 'mid'
    if prediction.get('tier')!=tier:
        raise ValueError('tier与已提供的全局分位阈值不一致')
    if not isinstance(obj.get('limitations'),list) or not obj['limitations']:
        raise ValueError('缺少局限')
    return obj


def canonical_prediction(obj,prior):
    """Tier is a deterministic projection, not another LLM prediction. Never alter neg_ratio."""
    copy=json.loads(json.dumps(obj,ensure_ascii=False))
    p=copy.get('prediction',{})
    value=p.get('neg_ratio')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('无合法数值，不能通过档位归一化补造预测')
    derived='high' if value>=prior['P75'] else 'low' if value<=prior['P25'] else 'mid'
    if p.get('tier')!=derived:
        copy['protocol_normalization']={'model_reported_tier':p.get('tier'),'derived_tier':derived,
                                        'neg_ratio_unchanged':True,'method':'fixed public P25/P75 thresholds',
                                        'free_text_not_semantically_rereviewed':True}
        copy.setdefault('limitations',[]).append('档位以数值和公开阈值的程序映射为准；原正文档位措辞未再次语义复核。')
    p['tier']=derived
    copy['prediction']=p
    return validate_prediction(copy,prior)


class RequestPool:
    """All six group allocations exist before any paid request. No group can borrow another's quota."""
    def __init__(self,out,allocations):
        self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        if sum(v['max_calls'] for v in allocations.values())>18 or sum(v['max_tokens'] for v in allocations.values())>72000:
            raise ValueError('配额超过本轮授权')
        self.groups={k:{**v,'attempts':0,'tokens':0} for k,v in allocations.items()}
        self.rows=[]
        self.save()
    def save(self):
        (self.out/'allocation_ledger.json').write_text(json.dumps({'groups':self.groups,
            'requests':sum(g['attempts'] for g in self.groups.values()),
            'tokens':sum(g['tokens'] for g in self.groups.values()),
            'semantics':'separate 12000-token response-after quota per group; no borrowing; global 72000-token response-after gate'},ensure_ascii=False,indent=2),encoding='utf-8')
    def before(self,group,estimated_tokens=0):
        g=self.groups[group]
        if g['attempts']>=g['max_calls'] or g['tokens']>=g['max_tokens']:
            raise RuntimeError('本组配额耗尽，不借用其他配对组额度')
        if sum(x['tokens'] for x in self.groups.values())>=72000:
            raise RuntimeError('全局响应后护栏已达到，不再请求')
        if estimated_tokens>g['max_tokens']-g['tokens']:
            raise RuntimeError('本组剩余额度不足以保守容纳本次输入和最大输出；保留其他组配额')
        g['attempts']+=1
        self.save()
    def after(self,group,row):
        self.groups[group]['tokens']+=int(row.get('usage',{}).get('total_tokens',0))
        self.rows.append({'group':group,**row})
        with (self.out/'api_ledger.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(self.rows[-1],ensure_ascii=False)+'\n')
        self.save()


class JsonSession:
    def __init__(self,pool,group):
        self.pool,self.group=pool,group
        self.client=LLMClient(timeout=75,max_retries=1)
        self.out=pool.out/group
        self.out.mkdir(parents=True,exist_ok=True)
    def call(self,stage,system,data):
        payload={'model':self.client.model,'temperature':0,'max_tokens':800,
                 'response_format':{'type':'json_object'},
                 'messages':[{'role':'system','content':system+' 只输出合法JSON对象。不要代码围栏。'},
                             {'role':'user','content':json.dumps(data,ensure_ascii=False)}]}
        if len(payload['messages'][1]['content'])>5500:
            raise ValueError('输入过大，停止而不静默截断')
        # UTF-8 bytes plus generous chat overhead is a conservative preflight,
        # not a claim of exact vendor tokenization. Actual usage remains authoritative.
        estimate=len(json.dumps(payload['messages'],ensure_ascii=False).encode('utf-8'))+800+512
        self.pool.before(self.group,estimate)
        try:
            response=self.client.post_chat(payload,tag=self.group+':'+stage,max_retries=1)
        except Exception as exc:
            self.pool.after(self.group,{'stage':stage,'error':str(exc),'usage':{}})
            raise
        (self.out/(stage+'_response.json')).write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
        self.pool.after(self.group,{'stage':stage,'usage':response.get('usage',{}),
                                  'finish_reason':response['choices'][0].get('finish_reason')})
        msg=response['choices'][0]
        if msg.get('finish_reason')!='stop':
            raise ValueError('响应未正常结束，拒绝计为成功')
        obj=json.loads(msg['message']['content'])
        if not isinstance(obj,dict):
            raise ValueError('输出不是JSON对象')
        (self.out/(stage+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
        return obj


PREDICTION_PROMPT=(
    '你是舆情数值估计分析师。只基于给定可观测事实和群体先验推断，不存在该事件目标真值；'
    '不得把高赞、粉丝或热度直接说成负面情绪证据；只能作为有不确定性的结构侧证。'
    '禁止把其他角色预测说成事实。输出answer（不超过120字）、'
    'prediction对象（neg_ratio为0～1数值，tier为high/mid/low，confidence为high/medium/low）、'
    'evidence（不超过3条）、limitations（至少1条）。'
    'tier必须根据你的预测值与给定P25/P75匹配。全文不超过450字。')


class CollaborativePredictor:
    def __init__(self,session):
        self.session=session
    def structure(self,s):
        obj=self.session.call('structure','你是传播结构研究员。基于给定事实找出3个最有用的结构信号。'
            '输出observations（字段、数值与谨慎解释的字符串列表）、hypothesis（neg_ratio数值估计，明确不是事实）、limitations。'
            '不超过220字，不依据事件名补造评论内容。',s['packet'])
        if not isinstance(obj.get('observations'),list):
            raise ValueError('结构角色缺少observations')
        return {'structure':obj}
    def counterevidence(self,s):
        # Independent view: no access to the first specialist's prediction.
        obj=self.session.call('counterevidence','你是统计反证研究员。独立检查同一组事实，指出结构信号可能有的相反解释与抽样限制。'
            '输出alternatives（不超过3条）、hypothesis（neg_ratio数值估计）、limitations。'
            '不要看到高赞就判负面，不超过220字。',s['packet'])
        if not isinstance(obj.get('alternatives'),list):
            raise ValueError('反证角色缺少alternatives')
        return {'counterevidence':obj}
    def draft(self,s):
        obj=self.session.call('draft',PREDICTION_PROMPT,{k:v for k,v in s.items() if k in ('packet','structure','counterevidence')})
        obj=canonical_prediction(obj,s['packet']['prior']['quantiles'])
        return {'draft':obj}
    def review(self,s):
        obj=self.session.call('review','你是独立Critic。审核数值估计是否与给定事实及分位阈值一致，是否把推断说成实测、忽略反证。'
            '输出approved布尔值及issues字符串列表；有任何具体问题时approved必须为false。'
            '只评估证据与逻辑，不因你偏好另一数值就否决。不超过200字。',
            {'packet':s['packet'],'draft':s['draft'],'counterevidence':s.get('counterevidence')})
        if type(obj.get('approved')) is not bool or not isinstance(obj.get('issues'),list):
            raise ValueError('Critic输出格式不符')
        if obj['issues']:
            obj['approved']=False
        return {'review':obj}
    def self_review(self,s):
        obj=self.session.call('self_review',PREDICTION_PROMPT+
            '现在检查你自己的上一版答复，只输出approved布尔值与issues字符串列表；有具体问题时approved为false。',
            {'packet':s['packet'],'your_previous_answer':s['draft']})
        if type(obj.get('approved')) is not bool or not isinstance(obj.get('issues'),list):
            raise ValueError('自检输出格式不符')
        if obj['issues']:
            obj['approved']=False
        return {'review':obj}
    def revision(self,s):
        obj=self.session.call('revision',PREDICTION_PROMPT+'根据复核意见修订；不要补造证据，不需要为了修改而强行改变数值。',
            {k:s[k] for k in ['packet','draft','review']})
        obj=canonical_prediction(obj,s['packet']['prior']['quantiles'])
        return {'draft':obj,'revised':True}
    def finish(self,s):
        validate_prediction(s['draft'],s['packet']['prior']['quantiles'])
        status='completed_with_revision' if s.get('revised') else 'completed'
        if s['draft'].get('protocol_normalization'):
            status='completed_with_protocol_normalization'
        return {'status':status}
    def graph(self,strategy,checkpointer=None):
        from langgraph.graph import StateGraph,START,END
        if strategy not in ('single','single_self_review','collaborative'):
            raise ValueError('未知策略')
        g=StateGraph(GroupState)
        g.add_node('draft',self.draft)
        g.add_node('finish',self.finish)
        if strategy=='collaborative':
            for name in ['structure','counterevidence']:
                g.add_node(name,getattr(self,name))
            g.add_edge(START,'structure')
            g.add_edge('structure','counterevidence')
            g.add_edge('counterevidence','draft')
        else:
            g.add_edge(START,'draft')
        if strategy=='single':
            g.add_edge('draft','finish')
        else:
            g.add_node('review',self.review if strategy=='collaborative' else self.self_review)
            g.add_node('revision',self.revision)
            g.add_edge('draft','review')
            g.add_conditional_edges('review',lambda s:'finish' if s['review']['approved'] else 'revision',
                                     {'finish':'finish','revision':'revision'})
            g.add_edge('revision','finish')
        g.add_edge('finish',END)
        return g.compile(checkpointer=checkpointer)
