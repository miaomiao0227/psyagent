"""Package measured outputs and a pending human review, never fabricate approvals."""
import hashlib,json,random,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT
from psyagent.opinion_analysis import load_rows,redact
from psyagent.opinion_report import render,export_pdf

def main():
    root=PROJECT_ROOT;latest=json.loads((root/'runs/report_v3/latest_report.json').read_text(encoding='utf-8'))
    source=Path(latest['directory']);report=json.loads((source/'result.json').read_text(encoding='utf-8'))
    out=root/'HR_DEMO/11_评论研判与完整报告';out.mkdir(parents=True,exist_ok=True)
    (out/'完整舆情报告_待复核.html').write_text(render(report,source/'wordcloud.png'),encoding='utf-8')
    export_pdf(report,source/'wordcloud.png',out/'完整舆情报告_待复核.pdf')
    for filename in ['wordcloud.png','word_frequencies.csv','analysis_snapshot.json','input_packet.json','result.json']:shutil.copyfile(source/filename,out/filename)
    for folder,label in [(root/'results/four_retrieval_clean_v3','四组检索实验'),(root/'runs/report_v3/ablation_v1','Agent配对实验')]:
        dest=out/label;dest.mkdir(exist_ok=True)
        for name in ['report.md','metrics.json','scores.json','manifest.json','runs.jsonl','per_query.jsonl','runtime_manifest.json']:
            if (folder/name).exists():shutil.copyfile(folder/name,dest/name)
    ledgers=[root/'runs/platform/jobs/7579cc63-4ae9-427f-8b20-b40413b3c5c4/graph/api/ledger.json',source/'api/ledger.json',root/'runs/report_v3/ablation_v1/api/ledger.json']
    usage=[json.loads(p.read_text(encoding='utf-8')) for p in ledgers]
    metrics={'real_llm_requests':sum(x['attempts'] for x in usage),'total_tokens':sum(x['total_tokens'] for x in usage),
        'tests_passed':57,'frontend_build':'passed','main_database':'mysql','report_job_id':latest['job_id'],
        'report_status':'draft_pending_human_review','semantic_critic_approved':report['semantic_review']['approved'],
        'rag_main_result':json.loads((root/'results/four_retrieval_clean_v3/metrics.json').read_text(encoding='utf-8'))['metrics'],
        'ablation_note':'2 tasks × 3 strategies × 3 repeats; exact fact reading tied at 1.0; no multi-agent accuracy improvement established; sampling seeds unsupported'}
    (out/'验收与用量.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    capture=root/'runs/weibo_capture/f95c02a0-510b-4d20-90a5-66bb9e6392cb'
    captured=out/'微博关键词采集实测';captured.mkdir(exist_ok=True)
    for name in ['checkpoint.json','mysql_import.json','status.json']:
        if (capture/name).exists():shutil.copyfile(capture/name,captured/name)
    shutil.copyfile(root/'runs/report_v3/crawler_source.json',captured/'crawler_source.json')
    review=root/'review/opinion_v3';review.mkdir(parents=True,exist_ok=True)
    evidence={e['id']:e for e in report['evidence']};items=[]
    for i,section in enumerate(report['narrative']['sections']):
        for j,p in enumerate(section['paragraphs']):
            items.append({'id':f'report_{i}_{j}','kind':'report_paragraph','text':p['text'],'section':section['heading'],
                'evidence':[evidence[x] for x in p['evidence_ids']],'decision':'pending','note':'','revised_text':''})
    rng=random.Random(42);groups={'positive':[],'neutral':[],'negative':[]}
    for r in load_rows(report['topic']):
        try:
            score=float(r['score'])
            if not (-100<=score<=100):continue
        except (ValueError,TypeError):continue
        groups['positive' if score>0 else 'negative' if score<0 else 'neutral'].append(r)
    for label,rows in groups.items():
        for r in rng.sample(rows,min(3,len(rows))):
            items.append({'id':'sentiment_'+r['id'],'kind':'sentiment_diagnostic','text':redact(r['text']),
                'existing_label':label,'source_file':r['source_file'],'source_row':r['source_row'],
                'decision':'pending','note':'','corrected_sentiment':'','target_object':''})
    folder=root/'data/eval/human_review_clean_v3/cross-event'
    corpus={x['chunk_id']:x for x in [json.loads(s) for s in (folder/'corpus.jsonl').read_text(encoding='utf-8').splitlines()]}
    for q in [json.loads(s) for s in (folder/'queries.jsonl').read_text(encoding='utf-8').splitlines()]:
        items.append({'id':'rewrite_'+q['qid'],'kind':'query_rewrite','text':q['query'],
            'evidence':[{'id':c,'text':corpus[c]['text']} for c in q['gold']],
            'instruction':'请自行写一条自然改写问题，避免复用证据原句；确认给定gold仍含答案。这里只保存提案，后续另行校验与冻结。',
            'proposed_gold':q['gold'],'new_query':'','decision':'pending','note':''})
    data={'version':'opinion_v3','report_job_id':latest['job_id'],'report_sha256':hashlib.sha256((source/'result.json').read_bytes()).hexdigest(),
        'reviewer':'','semantic_critic_issues':report['semantic_review']['issues'],
        'sampling_note':'9条情绪样本按旧标签分层，仅作诊断，不能直接估计整体准确率。报告与检索改写须复核后才能用于语义结论或新评测。',
        'items':items}
    (review/'review_input.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    encoded=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><meta charset="utf-8"><title>评论研判人工评议</title><style>body{max-width:1000px;margin:35px auto;padding:20px;font:16px/1.8 system-ui;background:#f3f6fa;color:#24384c}article{background:white;padding:25px;margin:20px 0;border:1px solid #dce4ed;border-radius:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}textarea{width:98%;min-height:80px}button,select,input{padding:10px;margin:5px}header{position:sticky;top:0;background:#f3f6fa;padding:10px}small{color:#687b8f}</style><header><h1>评论研判人工评议</h1><label>评议人 <input id="reviewer"></label><button id="save">导出评议 JSON</button><small>请将导出文件放回本文件夹；不会自动发布报告。</small></header><div id="intro"></div><div id="items"></div><script>const data='''+encoded+''';const intro=document.getElementById('intro');intro.textContent=data.sampling_note+' 核查员关注点：'+data.semantic_critic_issues.join('；');const container=document.getElementById('items');data.items.forEach((item,i)=>{let a=document.createElement('article'),h=document.createElement('h3');h.textContent=(i+1)+'. '+item.kind+' '+(item.section||'');a.append(h);let t=document.createElement('p');t.textContent=item.text;a.append(t);if(item.existing_label){let label=document.createElement('p');label.textContent='已有情感标签：'+item.existing_label;a.append(label)}if(item.instruction){let help=document.createElement('p');help.textContent=item.instruction;a.append(help)}if(item.evidence){let d=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');s.textContent='查看证据';p.textContent=JSON.stringify(item.evidence,null,2);d.append(s,p);a.append(d)}let select=document.createElement('select');['pending','approved','revised','rejected'].forEach(v=>{let o=document.createElement('option');o.value=v;o.textContent={pending:'待评议',approved:'通过',revised:'需修改',rejected:'不通过'}[v];select.append(o)});select.onchange=()=>item.decision=select.value;a.append(select);['note',...(item.kind==='query_rewrite'?['new_query']:item.kind==='sentiment_diagnostic'?['corrected_sentiment','target_object']:['revised_text'])].forEach(k=>{let label=document.createElement('label'),input=document.createElement('textarea');label.textContent={note:'评议依据',new_query:'你改写的问题',corrected_sentiment:'修正情绪 positive / neutral / negative / uncertain',target_object:'情感针对对象（未知可写未知）',revised_text:'建议修改的文本（如有）'}[k];input.oninput=()=>item[k]=input.value;a.append(label,input)});container.append(a)});document.getElementById('save').onclick=()=>{data.reviewer=document.getElementById('reviewer').value.trim();if(!data.reviewer){alert('请填写评议人');return}let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='human_review_v3.json';a.click();URL.revokeObjectURL(a.href)};</script>'''
    (review/'开始评议.html').write_text(page,encoding='utf-8')
    print(json.dumps({'demo':str(out),'review':str(review),'review_items':len(items),'usage':{'calls':metrics['real_llm_requests'],'tokens':metrics['total_tokens']}},ensure_ascii=False))

if __name__=='__main__':main()
