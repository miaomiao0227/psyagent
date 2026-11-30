"""Isolated MediaCrawler adapter. Manual QR login; no account/proxy rotation."""
import argparse,asyncio,json,os,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--vendor',type=Path,required=True);p.add_argument('--keyword',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=1);p.add_argument('--pages',type=int,default=2)
    p.add_argument('--comments-per-post',type=int,default=20)
    a=p.parse_args()
    if not 1<=a.pages<=50 or a.start<1 or not 1<=a.comments_per_post<=100:raise ValueError('page/comment limits invalid')
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    os.chdir(a.vendor);sys.path.insert(0,str(a.vendor.resolve()))
    import config
    config.PLATFORM='wb';config.KEYWORDS=a.keyword;config.LOGIN_TYPE='qrcode';config.CRAWLER_TYPE='search'
    config.START_PAGE=a.start;config.CRAWLER_MAX_NOTES_COUNT=a.pages*10;config.ENABLE_GET_COMMENTS=True
    config.CRAWLER_MAX_COMMENTS_COUNT_SINGLENOTES=a.comments_per_post;config.ENABLE_GET_SUB_COMMENTS=False
    config.MAX_CONCURRENCY_NUM=1;config.CRAWLER_MAX_SLEEP_SEC=3;config.ENABLE_IP_PROXY=False
    config.SAVE_DATA_OPTION='jsonl';config.ENABLE_GET_MEDIA=False;config.CDP_CONNECT_EXISTING=False
    config.ENABLE_CDP_MODE=True;config.CDP_HEADLESS=False;config.HEADLESS=False
    config.CDP_DEBUG_PORT=9237
    browser=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    if browser.exists():config.CUSTOM_BROWSER_PATH=str(browser)
    from media_platform.weibo.core import WeiboCrawler
    from media_platform.weibo.client import WeiboClient
    from store import weibo
    state={'keyword':a.keyword,'start_page':a.start,'completed_pages':0,'next_page':a.start,
        'posts':0,'comments':0,'state':'awaiting_login','checkpoint_every_pages':50,'session_policy':'manual login if expired; no bypass of access restrictions'}
    checkpoint=a.out/'checkpoint.json'
    def save():checkpoint.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    class AccessStop(BaseException):pass
    # Upstream has a five-attempt request decorator; this adapter intentionally
    # uses one attempt, stopping the search on access/network failures.
    original_request=getattr(WeiboClient.request,'__wrapped__',WeiboClient.request)
    async def request(client,*args,**kwargs):
        try:return await original_request(client,*args,**kwargs)
        except Exception as exc:
            request_url=kwargs.get('url',args[1] if len(args)>1 else '')
            if str(exc).startswith('还没有人评论') and '/comments/hotflow' in str(request_url):
                state['empty_comment_responses']=state.get('empty_comment_responses',0)+1;save()
                return {'data':[],'max_id':0,'max_id_type':0}
            if state['state']=='running':
                state['error_type']=type(exc).__name__;state['state']='blocked';save()
                raise AccessStop() from exc
            raise
    WeiboClient.request=request
    class Sink:
        async def store_content(self,content_item):
            with (a.out/'posts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(content_item,ensure_ascii=False)+'\n')
            state['posts']+=1;save()
        async def store_comment(self,comment_item):
            with (a.out/'comments.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(comment_item,ensure_ascii=False)+'\n')
            state['comments']+=1;save()
    weibo.WeibostoreFactory.create_store=staticmethod(lambda:Sink())
    original_search=WeiboClient.get_note_by_keyword
    async def search(client,*args,**kwargs):
        page=kwargs.get('page')
        if page is None:raise ValueError('upstream search-page contract changed')
        if page>=a.start+a.pages:raise RuntimeError('configured page boundary reached')
        state['requested_page']=page;state['state']='running';save()
        return await original_search(client,*args,**kwargs)
    WeiboClient.get_note_by_keyword=search
    original_comments=WeiboCrawler.batch_get_notes_comments
    async def comments(crawler,ids):
        await original_comments(crawler,ids)
        state['completed_pages']+=1;state['next_page']=state['requested_page']+1;save()
    WeiboCrawler.batch_get_notes_comments=comments
    save()
    try:
        asyncio.run(WeiboCrawler().start())
        state['state']='session_check_required' if state['completed_pages']>=50 else 'completed'
    except AccessStop:
        state['state']='blocked';save();raise RuntimeError('collection stopped after request failure; checkpoint preserved')
    except KeyboardInterrupt:state['state']='interrupted'
    except Exception as exc:
        state['state']='blocked';state['error_type']=type(exc).__name__
        # No automatic retry, forced reauthentication, or substitute records.
        raise
    finally:save();print(json.dumps(state,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
