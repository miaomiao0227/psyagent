"""Traceable heuristic claim segmentation; no silent evidence truncation."""
import hashlib,json,re

def split_claim(text):
    # Preserve quoted comments and decimal punctuation.
    parts=[];buf='';quoted=False
    for ch in text:
        if ch in '“「':quoted=True
        if ch in '”」':quoted=False
        buf+=ch
        if ch in '。；\n' and not quoted:
            if buf.strip():parts.append(buf.strip())
            buf=''
    if buf.strip():parts.append(buf.strip())
    return parts

def prepare(report):
    analysis=report['analysis'];index={e['id']:dict(e) for e in report['evidence']}
    comments={r['id']:r for c in analysis['clusters'] for r in c['representatives']}
    for key,e in index.items():
        if key in comments:
            r=comments[key]
            e['text']=json.dumps({k:r[k] for k in ('text','sentiment','date') if k in r},ensure_ascii=False)
        # Keep numbers, dates, quotes and sentiment labels; omit only provenance display metadata.
        if key.startswith('cluster_'):
            cluster=next((c for c in analysis['clusters'] if c['id']==key),None)
            if cluster:
                e['text']=json.dumps({**{k:v for k,v in cluster.items() if k!='representatives'},'representatives':[{k:r[k] for k in ('id','text','sentiment','date') if k in r} for r in cluster['representatives']]},ensure_ascii=False)
    rows=[]
    for i,section in enumerate(report['narrative']['sections']):
        for j,p in enumerate(section['paragraphs']):
            for k,claim in enumerate(split_claim(p['text'])):
                refs=p.get('evidence_ids',[])
                advisory=bool(re.match(r'^(建议|应当|可考虑|下一步建议)',claim)) or any(word in section.get('heading','') for word in ('建议','行动','后续跟踪'))
                row={'id':hashlib.sha256((report['topic']+str(i)+str(j)+str(k)+claim).encode()).hexdigest()[:24],
                     'section':i,'paragraph':j,'sentence':k,'claim':claim,'parent_text':p['text'],
                     'evidence':[{'id':ref,'text':index[ref].get('text',index[ref].get('payload',{}).get('text',''))} for ref in refs if ref in index],
                     'invalid_references':[ref for ref in refs if ref not in index],
                     'route':'advisory_review' if advisory else 'fact_check','segmentation':'heuristic; original retained','topic':report['topic']}
                rows.append(row)
    return rows

def classify_packet(row,critic):
    if row['invalid_references']:return {'prediction':'invalid_reference','status':'blocked'}
    if row['route']=='advisory_review':return {'prediction':None,'status':'advisory_review','reason':'not auto-approved as factual claim'}
    try:return {'prediction':critic.classify(row['claim'],row['evidence']),'status':'completed'}
    except ValueError as exc:
        if 'exceeds validated length' not in str(exc):raise
        return {'prediction':None,'status':'needs_evidence_review','reason':'full evidence exceeds model limit; no evidence discarded'}
