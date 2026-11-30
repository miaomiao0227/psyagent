import json, hashlib, shutil, sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    folder=ROOT/'review/opinion_v3'; original=read(folder/'review_input.json'); review=read(folder/'human_review_v3.json')
    source=ROOT/'runs/platform/jobs'/review['report_job_id']/'graph'
    assert hashlib.sha256((source/'result.json').read_bytes()).hexdigest()==review['report_sha256']
    old={x['id']:x for x in original['items']}; items=review['items']
    assert len(items)==len(old)==len({x['id'] for x in items})
    mutable={'decision','note','revised_text','corrected_sentiment','target_object','new_query'}
    for x in items:
        assert x['id'] in old
        assert x['decision'] in {'approved','revised','rejected','pending'}
        assert all(x.get(k)==v for k,v in old[x['id']].items() if k not in mutable)
    out=ROOT/'runs/report_v3/closure'; out.mkdir(parents=True,exist_ok=True)
    suite=ROOT/'data/eval/human_rewrite_final_v3'
    base=ROOT/'data/eval/human_review_clean_v3'
    shutil.copytree(base/'same-event',suite/'same-event',dirs_exist_ok=True)
    cross=suite/'cross-event';cross.mkdir(parents=True,exist_ok=True)
    shutil.copy2(base/'cross-event/corpus.jsonl',cross/'corpus.jsonl')
    queries={x['qid']:x for x in map(json.loads,(base/'cross-event/queries.jsonl').read_text('utf-8').splitlines())}
    accepted=[];annotations=[];excluded=[]
    for x in items:
        if x['kind']!='query_rewrite':continue
        if x['decision'] not in {'approved','revised'}:
            excluded.append(x['id']);continue
        qid=x['id'].removeprefix('rewrite_');q=dict(queries[qid])
        assert x['new_query'].strip() and q['gold']==x['proposed_gold']
        q['query']=x['new_query'].strip();accepted.append(q)
        annotations.append(dict(qid=qid,annotator=review['reviewer'],decision='approved',note='Human rewrite approved in human_review_v3.json; original gold retained.'))
    for name,rows in [('queries',accepted),('annotations',annotations)]:
        (cross/(name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
    sentiment=[];matrix=Counter()
    for x in items:
        if x['kind']!='sentiment_diagnostic':continue
        label=x['corrected_sentiment'].strip() if x['decision']=='revised' else x['existing_label']
        assert label in {'positive','neutral','negative'}
        matrix[x['existing_label']+'->'+label]+=1
        sentiment.append(dict(id=x['id'],original=x['existing_label'],reviewed=label,target_object=x.get('target_object',''),target_status='unannotated',decision=x['decision']))
    write(out/'sentiment_diagnostic.json',dict(n=len(sentiment),agreement=sum(x['original']==x['reviewed'] for x in sentiment)/len(sentiment),confusion=dict(matrix),items=sentiment,scope='Stratified diagnostic sample; agreement is not population accuracy or event stance accuracy.'))
    result=read(source/'result.json')
    # Editorial revisions retain measured observations and do not manufacture causal or population evidence.
    result['narrative']['summary']='本报告基于25241条去重评论，结合情感标签统计、讨论趋势、主题聚类与公开资料，梳理日本核污染水排海事件的样本舆情特征，并提供代表评论、证据引用与研判建议。'
    edits={
      'report_0_1':'样本评论集中于2023年8月24日，单日16738条，其中中性7093条、正面5152条、负面4491条、未知2条，呈现事件启动当日的讨论峰值。',
      'report_1_0':'25238条具有有效历史情感分数的评论中，正面7843条（31.08%）、中性10527条（41.71%）、负面6868条（27.21%）。本节展示评论情感标签分布，情感对象另行标注。',
      'report_2_0':'主题聚类提取“日本、富士山、历史、记住”与“抵制、日货”等高频讨论线索；cluster_0包含22099条文本。代表评论提供原文与来源定位，辅助归纳讨论主题。',
      'report_2_1':'其余主题簇覆盖反对性表达、抵制诉求及“支持！落实！”等简短表达。簇占比描述词汇主题结构，具体立场结合评论对象和上下文判读。',
      'report_4_0':'代表评论中可见针对日本的激烈表达。研判中应区分情绪宣泄、抵制诉求与政策讨论，结合原文开展内容风险复核。',
      'report_5_1':'建议按讨论主题持续监测情绪表达与抵制诉求，结合人工标注完善情感对象识别，并保留采集批次、样本时间与证据来源，支持报告复核和持续更新。'
    }
    disposition=[]
    for si,sec in enumerate(result['narrative']['sections']):
        kept=[]
        for pi,p in enumerate(sec['paragraphs']):
            iid=f'report_{si}_{pi}'; item=next(x for x in items if x['id']==iid)
            if item['decision']=='rejected':
                disposition.append(dict(id=iid,action='removed',proposal=item.get('revised_text','')));continue
            if iid in edits:p['text']=edits[iid]
            kept.append(p)
            disposition.append(dict(id=iid,action='editorial_revision' if iid in edits else 'retained',proposal=item.get('revised_text','')))
        sec['paragraphs']=kept
    result['human_review_provenance']=dict(reviewer=review['reviewer'],source_sha256=hashlib.sha256((folder/'human_review_v3.json').read_bytes()).hexdigest(),disposition=disposition,semantic_status='editorially_revised_demo_not_independently_revalidated')
    result['status']='demo_final';write(out/'result.json',result)
    from psyagent.opinion_report import render,export_pdf
    (out/'index.html').write_text(render(result,source/'wordcloud.png',state='demo_final',version=3),encoding='utf-8')
    export_pdf(result,source/'wordcloud.png',out/'report.pdf',state='demo_final',version=3)
    receipt=dict(reviewer=review['reviewer'],review_items=len(items),rewrite_approved=len(accepted),rewrite_pending_excluded=excluded,same_event_scope='Unchanged original approved development set; not new rewrites.',api_calls_added=0,report_disposition=disposition)
    write(out/'review_receipt.json',receipt)
    demo=ROOT/'HR_DEMO/12_最终收尾';demo.mkdir(parents=True,exist_ok=True)
    for name in ['index.html','report.pdf','result.json','review_receipt.json','sentiment_diagnostic.json']:shutil.copy2(out/name,demo/name)
    print(json.dumps(receipt,ensure_ascii=True))
if __name__=='__main__':main()
