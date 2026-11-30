"""Keyword collection example -> isolated worker -> project MySQL bridge."""
import argparse,hashlib,json,os,subprocess,sys,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT
from psyagent.storage import Store,digest
from psyagent.opinion_analysis import redact

def bridge(folder,topic,store):
    posts=[];comments=[]
    p=folder/'posts.jsonl';c=folder/'comments.jsonl'
    if p.exists():
        for line in p.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if not row.get('note_id') or not row.get('content'):continue
            posts.append({'topic':topic,'title':row['content'][:120],'url':row['note_url'],'content':redact(row['content']),
                'published_at':row['create_date_time'][:10],'capture_method':'MediaCrawler keyword search; live batch separate from historical sample','evidence_kind':'weibo_post'})
    if c.exists():
        for line in c.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if not row.get('comment_id') or not row.get('content'):continue
            comments.append({'id':digest('weibo:'+str(row['comment_id'])),'topic':topic,'text':redact(row['content']),
                'score':None,'sentiment_status':'unlabelled_new_capture','date':row['create_date_time'],
                'post_id':str(row['note_id']),'platform_comment_id':str(row['comment_id']),
                'likes':row.get('comment_like_count'),'source_batch':folder.name,'origin':'live_weibo_keyword_capture'})
    result={'posts':store.ingest(posts,kind='weibo_keyword') if posts else {'input':0},
        'comments':store.import_comments(comments) if comments else {'inserted':0},
        'live_comments_have_no_invented_sentiment':True}
    (folder/'mysql_import.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--keyword',required=True);p.add_argument('--topic',required=True)
    p.add_argument('--pages',type=int,default=2);p.add_argument('--comments-per-post',type=int,default=20)
    p.add_argument('--resume',type=Path);p.add_argument('--import-only',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args();store=Store();store.initialize()
    if a.topic not in {e['topic'] for e in store.events()}:raise ValueError('topic must be a verified existing event')
    if a.import_only:
        print(json.dumps(bridge(a.import_only,a.topic,store),ensure_ascii=False));sys.exit(0)
    if not 1<=a.pages<=50:raise ValueError('one session must contain 1..50 search pages')
    vendor=PROJECT_ROOT/'tools/MediaCrawler-main';python=PROJECT_ROOT/'.venv-crawler/Scripts/python.exe'
    if not (vendor/'LICENSE').exists() or not python.exists():raise FileNotFoundError('collector source/environment not installed')
    folder=a.out or PROJECT_ROOT/'runs/weibo_capture'/str(uuid.uuid4());start=1
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'checkpoint.json').exists():raise ValueError('capture output exists; use --resume with a fresh --out')
    if a.resume:
        state=json.loads((a.resume/'checkpoint.json').read_text(encoding='utf-8'))
        if state['keyword']!=a.keyword:raise ValueError('resume keyword differs')
        start=state['next_page']
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ['API_KEY','PASSWORD','TOKEN','SECRET'])}
    env['PYTHONUTF8']='1'
    temp=PROJECT_ROOT/'runs/weibo_tmp';temp.mkdir(parents=True,exist_ok=True)
    env['TEMP']=env['TMP']=str(temp)
    env['MPLCONFIGDIR']=str(temp/'matplotlib')
    args=[str(python),str(PROJECT_ROOT/'scripts/weibo_worker.py'),'--vendor',str(vendor),'--keyword',a.keyword,
        '--out',str(folder),'--start',str(start),'--pages',str(a.pages),'--comments-per-post',str(a.comments_per_post)]
    completed=subprocess.run(args,cwd=PROJECT_ROOT,env=env,check=False)
    checkpoint=folder/'checkpoint.json'
    capture_state=json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else {}
    worker_exit=completed.returncode
    if capture_state.get('state') not in ('completed','session_check_required') and worker_exit==0:worker_exit=1
    # Persist any real partial records without pretending the collection succeeded.
    result=bridge(folder,a.topic,store)
    (folder/'status.json').write_text(json.dumps({'state':'completed' if worker_exit==0 else 'blocked',
        'worker_exit':worker_exit,'capture_state':capture_state.get('state'),'import':result},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'worker_exit':worker_exit,'folder':str(folder),'import':result},ensure_ascii=False))
    sys.exit(worker_exit)
