"""Prepare a pending-only human review pack from existing repository evidence.

No gold is auto-approved; no formal evaluation input/results are created.
"""
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.rag import EvidenceIndex


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    root=PROJECT_ROOT; out=root/'review/batch_20261017_01'
    if out.exists(): raise ValueError('review batch exists; do not regenerate or invalidate human work')
    out.mkdir(parents=True)
    source=root/'runs/evaluation/retrieval_v2_20261017'
    index=EvidenceIndex(source/'corpus.json')
    event_ids={d['topic']:d['source_group'] for d in index.documents.values() if d['source_group'].startswith('event')}
    corpus=[{'chunk_id':c['chunk_id'],'event_id':event_ids[c['topic']],'date':c['published_at'],'text':c['text'],
             'topic':c['topic'],'doc_id':c['doc_id'],'title':c['title'],'source':c['url'],
             'capture_method':c['capture_method']} for c in index.chunks]
    # Reuse development queries only. Do not inherit old rule-derived gold or rankings.
    existing=json.loads((source/'queries.json').read_text(encoding='utf-8'))
    queries=[]
    for q in existing:
        if q['split']!='dev': continue
        queries.append({'qid':'review_'+q['query_id'],'event_id':event_ids[q['event']],'topic':q['event'],
            'query':q['query'],'setting':'same-event','gold':[],'decision':'pending','note':'',
            'construction_type':'reused_development_template_query','is_extractive':'unreviewed',
            'origin_query_id':q['query_id']})
    topics=list(dict.fromkeys(q['topic'] for q in queries))
    for i,topic in enumerate(topics):
        other=topics[(i+1)%len(topics)]
        for dimension,question in [('scale','样本评论量与涉及帖子的数量有哪些记录'),
                                    ('time_geo','历史讨论的时间范围和IP属地分布有哪些记录')]:
            queries.append({'qid':f'review_cross_{event_ids[topic]}_{dimension}',
                'event_id':event_ids[topic],'topic':topic,'reference_topic':other,
                'query':f'为「{topic}」研判寻找其他事件的对照资料：关于「{other}」，{question}？',
                'setting':'cross-event','gold':[],'decision':'pending','note':'',
                'construction_type':'assistant_proposed_reference_question_pending_human_edit',
                'is_extractive':'unreviewed'})
    claims=[]; source_paths=[source/'corpus.json',source/'queries.json']
    for strategy in ('single','collaborative'):
        path=root/f'runs/workbench/paired_final_v4/case_0_{strategy}/result.json'
        if not path.exists(): continue
        source_paths.append(path); result=json.loads(path.read_text(encoding='utf-8'))
        for c in result['claims']:
            if c.get('kind')!='interpretation': continue
            claims.append({'item_id':strategy+'_'+c['id'],'strategy':strategy,'kind':'interpretation',
                'text':c['text'],'evidence_ids':c['evidence_ids'],'evidence':result['evidence'],
                'decision':'pending','note':'','revised_text':''})
        if result.get('narrative',{}).get('summary'):
            claims.append({'item_id':strategy+'_summary','strategy':strategy,'kind':'summary',
                'text':result['narrative']['summary'],'evidence_ids':[],'evidence':result['evidence'],
                'decision':'pending','note':'','revised_text':''})
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    pack={'bundle_id':identity,'reviewer':'','queries':queries,'claims':claims,'corpus':corpus,
        'source_hashes':hashes,'status':'awaiting_human_review',
        'purpose':'review/development only; not a fresh blind test set; no automatic gold approval'}
    dump(out/'review_data.json',pack)
    instructions='''# 人工评议说明

打开 `开始评议.html`，填写评议者姓名。页面离线运行，不发送数据、不调用API。

## 你需要评议的两部分

**检索问题：**读问题，必要时修改问题文字；核对事件及场景，在候选chunk中勾选直接支持答案的片段。不能因为同事件就全部勾选。same-event只看本事件；cross-event排除本事件。cross-event题目是待你修改确认的外部事件对照问题，不是已批准的正式题。

选择 approved 表示当前问题与所选gold通过；revised 表示做过修订；rejected 表示该题不适合使用；pending表示暂未判断。通过或修订必须勾选gold，不会为你预填。请备注必要理由，并判断是否属于抽取式问题。既有问题来自开发集且已被模型实验观察，不能包装成全新盲测集；正式泛化验证还需新问题。

**报告结论：**判断原文是否由证据支持，有无数值、时间、属地、预测/实测或因果混淆。approved表示结论受到支持；revised需填写修订文字与理由；rejected表示不支持；pending表示暂未判断。每项可展开当次实际证据，不把模型critic意见当作标准答案。

评议完成点击“导出评议JSON”，把导出的文件放回本目录或告诉我文件路径。我会先校验，再向你报告批准/修订/排除数量。只要仍有pending，就不进入依赖标注的正式检索或多Agent评测。无需标注全部原始评论。

浏览器自动保存只是辅助，请务必导出JSON；更换浏览器不会自动同步。可用“载入评议文件”恢复导出的文件。不要把所有条目改为approved而不阅读证据。

## 当前材料来源

chunk来自项目已有事件事实卡和公开资料摘要，不是新增爬取的原文；新闻摘要的采集方式保留在每个来源字段中。问题与结论均为待评议材料，不代表其内容已被人工确认。正式data/eval目录不会在此阶段自动生成。
'''
    (out/'如何评议.md').write_text(instructions,encoding='utf-8')
    template=(root/'web/human_review_template.html').read_text(encoding='utf-8')
    encoded=json.dumps(pack,ensure_ascii=False).replace('<','\\u003c')
    (out/'开始评议.html').write_text(template.replace('__REVIEW_DATA__',encoded),encoding='utf-8')
    metrics={'status':'awaiting_human_review','queries':len(queries),
        'same_event_queries':sum(q['setting']=='same-event' for q in queries),
        'cross_event_queries':sum(q['setting']=='cross-event' for q in queries),
        'report_items':len(claims),'candidate_chunks':len(corpus),
        'approved_queries':0,'approved_report_items':0,'api_calls':0,
        'quality_metrics':'TODO: awaiting human judgement; no recall/MRR/accuracy computed'}
    dump(out/'评议进度.json',metrics)
    demo=root/'HR_DEMO/08_人工评议'; shutil.copytree(out,demo)
    print(json.dumps({'review_dir':str(out),'demo_copy':str(demo),'progress':metrics},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
