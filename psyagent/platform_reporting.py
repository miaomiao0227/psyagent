"""Standalone polished report; actual measurements, provenance and publication state."""
import html
import json


def render_report(result,state='draft',version=1):
    esc=lambda v:html.escape(str(v))
    facts=result['result']['outputs']['get_event_profile']['data']
    pred=result['result']['outputs'].get('predict_sentiment',{})
    prediction=f"{pred['data']['value']:.2%}" if pred.get('ok') else '待补充'
    temporal=result['result']['outputs'].get('analyze_temporal',{})
    peak=temporal.get('data',{}).get('peak',{}) if temporal.get('ok') else {}
    geography=result['result']['outputs'].get('analyze_geography',{})
    geo=geography.get('data',{}).get('top_provinces',[])[:6] if geography.get('ok') else []
    labels={'draft':'待复核','published':'已发布'}
    cards=''.join('<article><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong></article>' for label,value in
        [('样本评论',f"{facts['n_comments']:,}"),('模型估计消极占比',prediction),('讨论峰值日',peak.get('date','待补充')),
         ('证据记录',len(result['evidence']))])
    def display_claim(c):
        refs=c['evidence_ids']
        if 'analyze_temporal' in refs:
            return f"峰值日 {peak.get('date','待补充')}，当日评论 {peak.get('n','待补充')} 条；占样本 {peak.get('share_of_total',0):.2%}。"
        if 'analyze_geography' in refs:
            return '；'.join(f"{g['province']} {g['n']} 条" for g in geo)+'。按评论 IP 属地统计。'
        if 'predict_sentiment' in refs: return prediction+'（本地模型估计）'
        return c.get('value',c.get('excerpt','解释性判断'))
    claims=''.join('<li><b>'+esc(c['text'])+'</b><p>'+esc(display_claim(c))+'</p><small>依据：'+esc(', '.join(c['evidence_ids']))+'</small></li>' for c in result['claims'])
    sources=''.join('<details><summary>'+esc(e['id'])+' · '+esc(e['kind'])+'</summary><p>'+esc(e['source'])+'</p><pre>'+esc(json.dumps(e['payload'],ensure_ascii=False,indent=2))+'</pre></details>' for e in result['evidence'])
    bars=''.join('<div class="bar"><span>'+esc(g['province'])+'</span><meter min="0" max="'+str(max([x['n'] for x in geo] or [1]))+'" value="'+str(g['n'])+'"></meter><b>'+esc(g['n'])+'</b></div>' for g in geo)
    publication=result.get('publication',{})
    approval='<p>复核人：'+esc(publication.get('reviewer',''))+' · '+esc(publication.get('approved_at',''))+'</p>' if state=='published' else ''
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'+esc(result['topic'])+' · 舆情研判报告</title><style>body{margin:0;background:#f3f6fb;color:#23334b;font:15px/1.8 system-ui}main{max-width:1120px;margin:auto;padding:40px 25px}h1{font-size:34px;line-height:1.4}.eyebrow{color:#167b70;letter-spacing:2px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}article,section{padding:24px;background:white;border:1px solid #e0e7f0;border-radius:14px;margin:20px 0}strong{display:block;font-size:27px;color:#176c64}small{color:#748398}li{margin:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}.bar{display:flex;gap:15px;align-items:center}.bar span{width:85px}meter{flex:1;height:18px}summary{cursor:pointer;padding:12px 0}button{padding:10px 20px;background:#176c64;color:white;border:0;border-radius:7px}@media print{button{display:none}body{background:white}details{break-inside:avoid}}</style><main><p class="eyebrow">PSYAGENT / PUBLIC OPINION INTELLIGENCE</p><h1>'+esc(result['topic'])+'</h1><p>'+labels.get(state,esc(state))+' · 报告版本 '+str(version)+' · 历史统计与证据研判</p>'+approval+'<div class="grid">'+cards+'</div><section><h2>研判依据</h2><p>数据时间：'+esc(facts['t_start'])+' 至 '+esc(facts['t_end'])+'。情绪比例为本地模型估计，传播统计与预测分别呈现。</p><ul>'+claims+'</ul></section><section><h2>评论来源分布</h2>'+bars+'<p>按样本IP属地统计。</p></section><section><h2>来源与引用</h2>'+sources+'</section><details><summary>执行记录与数据版本</summary><pre>'+esc(json.dumps(result['trace'],ensure_ascii=False,indent=2))+'</pre><p>运行方式：'+esc(result['mode'])+'</p></details><p><button onclick="window.print()">打印 / 保存PDF</button></p></main></html>'
