"""Verify live loopback SSE and report links; record reproducible delivery evidence."""
import json
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import dump


class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a': self.links += [v for k,v in attrs if k=='href']


def main():
    base='http://127.0.0.1:8765'
    def get(path):
        with urllib.request.urlopen(base+path,timeout=60) as r: return r.read()
    req=urllib.request.Request(base+'/api/jobs',data=json.dumps({'topic':'河南媒体评杨丞琳道歉'}).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=30) as r: job=json.load(r)
    stream=get(job['events']).decode()
    state=json.loads(get('/api/jobs/'+job['id']))
    page=get('/api/jobs/'+job['id']+'/report').decode()
    pack=PROJECT_ROOT/'HR_DEMO/07_证据研判工作台'
    parser=Links(); parser.feed((pack/'index.html').read_text(encoding='utf-8'))
    missing=[link for link in parser.links if not (pack/link).exists()]
    results={'live_http':{'job_id':job['id'],'status':state['status'],'sse_progress':stream.count('event: progress'),
        'sse_done':'event: done' in stream,'report_contains_ledger':'证据台账' in page},
        'static_links':{'checked':len(parser.links),'missing':missing},'api_calls':0}
    dump(PROJECT_ROOT/'runs/workbench/delivery_verification.json',results)
    print(json.dumps(results,ensure_ascii=False,indent=2))
    if missing or state['status']!='awaiting_human_review' or 'event: done' not in stream: sys.exit(1)


if __name__=='__main__': main()
