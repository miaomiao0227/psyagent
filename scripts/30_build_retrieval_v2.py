"""Build a 20-event source-grounded corpus; freeze relevance before retrieval."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.data import MeasurementView,TARGET_FIELDS


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017')
    args=ap.parse_args()
    out=args.out_dir
    if (out/'manifest.json').exists():
        ap.error('禁止覆盖已冻结的资料与问题')
    out.mkdir(parents=True,exist_ok=True)
    view=MeasurementView()
    names=view.topics()
    chosen=['河南媒体评杨丞琳道歉']
    for keyword in ['杨丞琳','猴痘','地震','藏毒','孩子']:
        for name in sorted(n for n in names if keyword in n)[:4]:
            if name not in chosen and len(chosen)<20:
                chosen.append(name)
    for name in sorted(names):
        if len(chosen)>=20:
            break
        if name not in chosen:
            chosen.append(name)
    documents=[]
    queries=[]
    # Dev/test are disjoint by event, not merely by question wording.
    titles={'scale':'样本规模与帖子来源','likes':'点赞互动与爆款集中','users':'参与账号与粉丝结构',
            'time':'观测日期和讨论持续时间','geo':'IP属地与地域口径','limits':'历史样本与信息边界'}
    for i,topic in enumerate(chosen):
        ev=view.get_event(topic)
        f=ev.facts
        assert not set(f)&set(TARGET_FIELDS)
        texts={
          'scale':f"话题「{topic}」的样本评论总量为{ev.n_comments}条，涉及微博帖子{f.get('n_weibo')}条，单帖子平均讨论数{f.get('comments_per_weibo')}。这是已有采集样本，不是全网覆盖人数。",
          'likes':f"话题「{topic}」的点赞合计为{f.get('like_sum')}，平均点赞{f.get('like_mean')}，最高点赞{f.get('like_max')}。高赞评论占比{f.get('high_like_ratio')}，零点赞占比{f.get('zero_like_ratio')}。互动数量不能直接证明情绪方向。",
          'users':f"话题「{topic}」的参与账号平均粉丝数{f.get('fans_mean')}，粉丝中位数{f.get('fans_median')}，粉丝九十分位{f.get('fans_p90')}，大V参与比例{f.get('big_v_ratio')}。以上用于描述参与者结构，不代表全部公众。",
          'time':f"话题「{topic}」的观测从{ev.t_start}到{ev.t_end}，跨度{f.get('span_days')}天，活跃讨论天数{f.get('active_days')}，峰值集中比例{f.get('peak_ratio')}。这些是历史统计，不是当前实时变化。",
          'geo':f"话题「{topic}」有{f.get('n_provinces')}种清洗后IP属地类别，包含可能的境外或未知记录，不等于中国省级地区数量，也不证明事件发生地。",
          'limits':f"话题「{topic}」的当前接口只提供规模、互动、用户和时空事实，不开放该事件情感标签；不能直接回答道歉或处置造成多少情绪变化，也不能核验未提供的最新处罚结果。"}
        for kind,content in texts.items():
            ident=f'event{i:02d}_{kind}'
            local='runs/agg/events_master.csv'
            documents.append({'doc_id':ident,'topic':topic,'title':topic+'｜'+titles[kind],
              'url':f'project://{local}#{ident}','local_path':local,'publisher':'本项目历史聚合数据',
              'source_group':f'event{i:02d}','published_at':'2026-10-17','evidence_kind':'observed_fact_card',
              'capture_method':'仅由MeasurementView生成；不含目标标签','content':content})
        split='dev' if i<4 else 'test'
        items=[('关于「'+topic+'」，我想了解留言规模以及分散在多少条帖子中。',['scale']),
               ('「'+topic+'」是大号参与多还是普通账号为主，哪里能查参与者结构？',['users']),
               ('想核对「'+topic+'」的地理分布和持续时间，需要哪几份资料？',['geo','time']),
               ('「'+topic+'」的讨论是不是集中在少数爆款，没获得互动的回复多不多？',['likes'])]
        for j,(query,kinds) in enumerate(items):
            queries.append({'query_id':f'{split}_{i:02d}_{j}','split':split,'query':query,
              'event':topic,'relevant_doc_ids':[f'event{i:02d}_{k}' for k in kinds],
              'rationale':'所需字段直接包含于指定事实卡，其他事件即使字段相同也不相关'})
    # Retain the original external material, rather than pretending all cards are news.
    documents+=json.loads((PROJECT_ROOT/'data/evidence/evidence_seed.json').read_text(encoding='utf-8'))['documents']
    for split,questions in [('dev_negative',['鲸鱼声纹识别方法','火星地幔组成']),
                            ('test_negative',['胰岛素泵维修说明','木星大气化学成分','海底光缆具体铺设坐标','最新法院判决全文'])]:
        for i,q in enumerate(questions):
            queries.append({'query_id':split+str(i),'split':split,'query':q,'event':None,'relevant_doc_ids':[],
                            'rationale':'语料无可支持该请求的证据，不应强答'})
    for name,obj in [('corpus.json',{'documents':documents}),('queries.json',queries)]:
        (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'status':'frozen_before_ranking','events':chosen,'dev_events':chosen[:4],'test_events':chosen[4:],
      'documents':len(documents),'test_queries':64,'candidate_pool':'all events together; no oracle event prefilter',
      'annotation':'programmatic source-field relevance; not independent human judgments',
      'scope':'120 derived fact cards + 3 public summaries; not 123 independently collected news articles',
      'tuning':'fixed RRF k=60; dev only for no-answer threshold; no test-based tuning',
      'hashes':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['corpus.json','queries.json']}}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'documents':len(documents),'events':len(chosen),'queries':len(queries),'output':str(out)},ensure_ascii=False))


if __name__=='__main__':
    main()
