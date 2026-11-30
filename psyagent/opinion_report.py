"""Self-contained evidence report and real PDF export; all charts use measured data."""
import base64,html,json
from pathlib import Path
from datetime import date

LABELS={'positive':'积极','neutral':'中性','negative':'消极'}
def render(result,wordcloud_path,state='draft',version=1):
    esc=lambda x:html.escape(str(x),quote=True)
    a=result['analysis'];n=result.get('narrative',{});valid=a['n_sentiment_valid']
    cards=[('有效样本评论',f"{a['n_comments']:,}"),('情绪标注覆盖',f"{valid/a['n_comments']:.2%}"),('讨论峰值',a['peak'].get('date','未提供')),('引用证据',str(len(result['evidence'])))]
    cards_html=''.join(f'<article><small>{esc(k)}</small><strong>{esc(v)}</strong></article>' for k,v in cards)
    sentiment=''.join(f'<div class="sentiment"><b>{LABELS[k]} {v["share"]:.1%}</b><meter value="{v["share"]}" min="0" max="1"></meter><span>{v["n"]:,} 条</span></div>' for k,v in a['sentiment'].items()) if valid else '<p>本批次尚无有效情感标注，不展示情绪占比。</p>'
    daily=a['daily'];mx=max([x['n'] for x in daily] or [1])
    start=date.fromisoformat(daily[0]['date']).toordinal() if daily else 0
    span=max(1,date.fromisoformat(daily[-1]['date']).toordinal()-start) if daily else 1
    points=' '.join(f'{40+(date.fromisoformat(x["date"]).toordinal()-start)/span*920:.1f},{220-x["n"]/mx*180:.1f}' for x in daily)
    chart=f'<svg viewBox="0 0 1000 260" role="img" aria-label="按日期统计的评论量"><path d="M40 30 V220 H970" fill="none" stroke="#ccd7e5"/><polyline points="{points}" fill="none" stroke="#168675" stroke-width="3"/><text x="40" y="250">{esc(daily[0]["date"] if daily else "")}</text><text x="800" y="250">{esc(daily[-1]["date"] if daily else "")}</text><text x="45" y="22">峰值尺度 {mx} 条</text></svg>'
    rows=''
    for x in sorted(daily,key=lambda x:-x['n'])[:10]:
        denominator=sum(x.get(k,0) for k in LABELS)
        negative=str(x.get('negative',0)) if denominator else '未标注'
        share=f"{x.get('negative',0)/denominator:.1%}" if denominator else '—'
        rows+=f"<tr><td>{esc(x['date'])}</td><td>{x['n']}</td><td>{negative}</td><td>{share}</td></tr>"

    clusters=''
    for c in a['clusters']:
        quotes=''.join(f'<blockquote>{esc(r["text"])}<small>{esc(r["date"])} · 样本 {esc(r["id"][:12])} · 情感判断 {esc(LABELS.get(r["sentiment"],"未标注"))}</small></blockquote>' for r in c['representatives'])
        clusters+=f'<article class="topic"><h3>{esc(" / ".join(c["keywords"][:5]))}</h3><p>主题簇 {c["id"]} · {c["n"]:,} 条 · 样本占比 {c["share"]:.1%}</p>{quotes}</article>'
    narrative=''
    for section in n.get('sections',[]):
        paragraphs=''.join('<p>'+esc(p['text'])+'</p><small>依据：'+esc(' · '.join(p.get('evidence_ids',[])))+'</small>' for p in section.get('paragraphs',[]))
        narrative+='<section><h2>'+esc(section['heading'])+'</h2>'+paragraphs+'</section>'
    feedback=result.get('feedback_loop')
    if feedback:
        narrative+='<section><h2>真实核查与修订过程</h2><p>LoRA核查 → 背景研究员复核 → 报告员修订 → LoRA再核查</p>'
        for stage in feedback['history']:
            review=stage['review']
            narrative+='<details><summary>V'+str(stage['cycle']+1)+' · '+str(len(review['findings']))+'个单元 · '+str(len(review['issues']))+'个待核实项</summary>'
            narrative+='<p>'+esc(stage['narrative'].get('summary',''))+'</p>'
            for section in stage['narrative'].get('sections',[]):
                narrative+='<h3>'+esc(section['heading'])+'</h3>'+''.join('<p>'+esc(p['text'])+'</p>' for p in section['paragraphs'])
            narrative+='<h3>核查意见</h3>'+''.join('<p>'+esc(i.get('reason',''))+'：'+esc(i.get('text',''))+'</p>' for i in review['issues'])+'</details>'
        narrative+='<p>已在本轮上限内完成修订。待核实事项保留，原稿与修订稿未自动发布。</p></section>'
    sources=''
    for e in result['evidence']:
        source=e.get('source','')
        link='<a href="'+esc(source)+'" target="_blank" rel="noopener noreferrer">原文来源 ↗</a>' if source.startswith('https://') else esc(source)
        sources+='<details><summary>'+esc(e['id'])+'</summary><p>'+link+'</p><pre>'+esc(e.get('text',''))+'</pre></details>'
    image=''
    if Path(wordcloud_path).is_file():image='<img alt="评论高频词词云" src="data:image/png;base64,'+base64.b64encode(Path(wordcloud_path).read_bytes()).decode()+'">'
    publication=result.get('publication',{})
    approval='<p>复核人 '+esc(publication.get('reviewer',''))+' · '+esc(publication.get('approved_at',''))+'</p>' if state=='published' else ''
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'''+esc(result['topic'])+''' · 舆情研究报告</title><style>
    :root{--ink:#22364b;--muted:#687c8c;--accent:#127d72;--bg:#f1f5f9;--card:white}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.9 system-ui,"Microsoft YaHei"}body.dark{--ink:#e0e9f3;--muted:#a6b9ca;--accent:#78d8bf;--bg:#101b28;--card:#1a2b3b}main{max-width:1100px;margin:auto;padding:44px 24px}h1{font-size:36px;line-height:1.5}h2{font-size:25px}h3{font-size:19px}section,article{background:var(--card);border:1px solid #879fac33;border-radius:16px;padding:28px;margin:24px 0}header small{color:var(--accent);letter-spacing:3px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}.grid article{margin:0}strong{display:block;color:var(--accent);font-size:28px}small{display:block;color:var(--muted);overflow-wrap:anywhere}button{padding:12px 20px;border:0;border-radius:8px;background:#167e73;color:white;cursor:pointer;margin-right:10px}.summary{font-size:18px}.sentiment{display:grid;grid-template-columns:130px 1fr 100px;gap:16px;align-items:center;margin:14px 0}meter{width:100%;height:22px}svg,img{width:100%;height:auto}svg text{fill:var(--muted);font-size:13px}blockquote{border-left:3px solid #78b6a8;margin:18px 0;padding:10px 18px;background:#89b5a511}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #879fac33}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.8 system-ui}summary{cursor:pointer;padding:12px 0}a{color:var(--accent)}.pill{display:inline-block;background:#8ab9ad22;padding:4px 12px;border-radius:20px;font-size:13px}@media print{body{background:white}.controls{display:none}main{padding:0}section{break-inside:auto}article,blockquote,svg{break-inside:avoid}h2,h3{break-after:avoid}a{color:#234}details{display:block}}@media(max-width:650px){h1{font-size:27px}.sentiment{grid-template-columns:110px 1fr}section,article{padding:18px}}
    </style><main><header><small>PSYAGENT / EVIDENCE-BASED RESEARCH</small><h1>'''+esc(result['topic'])+'''</h1><p>舆情研究报告 · <span class="pill">'''+('已发布' if state=='published' else '待人工复核')+f''' · v{version}</span></p>'''+approval+'''<div class="controls"><button onclick="document.body.classList.toggle('dark')">切换模式</button><button onclick="window.print()">打印 / 保存 PDF</button></div></header><section><h2>报告总览</h2><p class="summary">'''+esc(n.get('summary','基于历史评论样本、情感分数与公开资料生成的可追溯事件研究。'))+'''</p><div class="grid">'''+cards_html+'''</div></section><section><h2>情绪分布</h2>'''+sentiment+f'''<p>分母：{valid:,} 条具有可判定情感结果的去重评论。{esc(a['sentiment_method'])}。</p></section><section><h2>讨论演化与重点日期</h2>'''+chart+'''<table><tr><th>日期</th><th>评论量</th><th>消极评论</th><th>当日有效分数中占比</th></tr>'''+rows+'''</table></section><section><h2>评论高频词</h2>'''+image+'''<p>基于评论分词和停用词过滤；高频不等于支持、反对或因果关系。</p></section><section><h2>主要讨论主题与代表评论</h2><p>词汇主题簇采用 TF-IDF 与聚类生成，代表摘录按中心相似度选择。它们用于阅读定位，不直接认定立场，也不代表全体公众。</p>'''+clusters+'''</section>'''+narrative+'''<section><h2>来源与证据索引</h2>'''+sources+'''</section><section><h2>数据与分析方法</h2><p>'''+esc(a['scope'])+f'''。原始选中 {a['raw_rows']:,} 条，移除空文本 {a['n_empty']} 条、重复记录 {a['n_duplicates']} 条；未知情感分数 {a['n_sentiment_unknown']} 条，异常日期 {a['n_invalid_dates']} 条。</p><p>'''+esc(result['mode'])+'''；原始数据与模型输出分别保存，人工复核后形成独立发布版本。</p><details><summary>执行轨迹与程序校验</summary><pre>'''+esc(json.dumps({'trace':result['trace'],'validation':result['validation'],'semantic_review':result.get('semantic_review')},ensure_ascii=False,indent=2))+'''</pre></details></section></main></html>'''

def export_pdf(result,wordcloud_path,path,state='draft',version=1):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    styles=getSampleStyleSheet()
    for k in ['Normal','Title','Heading1','Heading2','Heading3']:styles[k].fontName='STSong-Light';styles[k].wordWrap='CJK';styles[k].leading=20
    for k in ['Heading1','Heading2','Heading3']:styles[k].keepWithNext=True
    styles['Normal'].fontSize=10;styles['Normal'].spaceAfter=9
    esc=lambda x:html.escape(str(x))
    a=result['analysis'];story=[]
    aliases={e['id']:f'E{i+1:02}' for i,e in enumerate(result['evidence'])}
    def para(text,style='Normal'):story.append(Paragraph(esc(text).replace('\n','<br/>'),styles[style]))
    para(result['topic'],'Title');para('舆情研究报告 · '+('已发布' if state=='published' else '待人工复核')+f' · v{version}')
    para(result.get('narrative',{}).get('summary','历史评论样本研究'))
    para('样本与情绪分布','Heading1')
    para(f"有效文本 {a['n_comments']:,} 条；情绪分母 {a['n_sentiment_valid']:,} 条。")
    if a['n_sentiment_valid']:
        for k,v in a['sentiment'].items():para(f"{LABELS[k]}：{v['n']:,} 条，占 {v['share']:.2%}")
    else:para('本批次无有效情感标注，不展示正中负占比。')
    para(a['sentiment_method'])
    para('讨论演化','Heading1')
    para('峰值日期：'+str(a['peak'].get('date'))+'；峰值评论量：'+str(a['peak'].get('n')))
    rows=[['日期','评论数','消极评论数']]+[[x['date'],str(x['n']),str(x.get('negative',0)) if sum(x.get(k,0) for k in LABELS) else '未标注'] for x in sorted(a['daily'],key=lambda x:-x['n'])[:10]]
    from reportlab.graphics.shapes import Drawing,Line,PolyLine,String
    drawing=Drawing(450,145)
    mx=max([x['n'] for x in a['daily']] or [1])
    first=date.fromisoformat(a['daily'][0]['date']).toordinal();span=max(1,date.fromisoformat(a['daily'][-1]['date']).toordinal()-first)
    drawing.add(Line(10,20,440,20,strokeColor=colors.lightgrey))
    drawing.add(PolyLine([v for x in a['daily'] for v in (10+(date.fromisoformat(x['date']).toordinal()-first)/span*430,20+x['n']/mx*110)],strokeColor=colors.HexColor('#167e73'),strokeWidth=1.5))
    for x,label in [(10,a['daily'][0]['date']),(350,a['daily'][-1]['date'])]:drawing.add(String(x,4,label,fontName='STSong-Light',fontSize=9))
    story.append(drawing)
    table=Table(rows,colWidths=[190,120,140],repeatRows=1);table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('GRID',(0,0),(-1,-1),.3,colors.lightgrey),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4f2ef')),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.append(KeepTogether(table))
    para('评论高频词','Heading1')
    if Path(wordcloud_path).exists():story.append(Image(str(wordcloud_path),width=450,height=187.5))
    para('主题与代表评论','Heading1')
    for c in a['clusters']:
        para(' / '.join(c['keywords'][:5]),'Heading2');para(f"{c['id']}：{c['n']} 条；样本占比 {c['share']:.2%}。词汇主题簇不等于观点立场。")
        for r in c['representatives']:para(r['text']);para('样本引用：'+aliases.get(r['id'],r['id'][:12])+' · '+r['date']+' · '+str(r.get('source_file',''))+':'+str(r.get('source_row','')))
    for s in result.get('narrative',{}).get('sections',[]):
        para(s['heading'],'Heading1')
        for p in s.get('paragraphs',[]):para(p['text']);para('依据：'+' / '.join(aliases.get(x,x) for x in p.get('evidence_ids',[])))
    para('来源与方法','Heading1')
    para(a['scope']);para(f"原始 {a['raw_rows']} 条；重复 {a['n_duplicates']} 条；空文本 {a['n_empty']} 条。")
    index=[['引用','记录标识（完整哈希见配套JSON）']]+[[aliases[e['id']],e['id'] if len(e['id'])<25 else e['id'][:16]+'…'] for e in result['evidence']]
    table=Table(index,colWidths=[55,395],repeatRows=1);table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),3),('LINEBELOW',(0,0),(-1,0),.4,colors.lightgrey)]));story.append(table)
    for e in result['evidence']:
        if e['id'].startswith('public_source'):
            para(aliases[e['id']]+' · '+e.get('title',''),'Heading3');para(e.get('source',''));para(e.get('text','')[:180]+'（节录；完整证据见配套HTML与JSON）')
    def footer(canvas,doc):
        canvas.setFont('STSong-Light',8);canvas.drawString(42,24,'PsyAgent · '+('已发布' if state=='published' else '待人工复核'));canvas.drawRightString(550,24,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(595.28,841.89),rightMargin=42,leftMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)

