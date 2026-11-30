"""Freeze a small source-grounded relevance suite, then evaluate without HTTP."""
import argparse
import hashlib
import json
import shutil
import socket
import sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.data import MeasurementView
from psyagent.rag import EvidenceIndex

TOPIC='河南媒体评杨丞琳道歉'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_suite(out):
    seed=PROJECT_ROOT/'data/evidence/evidence_seed.json'
    docs=json.loads(seed.read_text(encoding='utf-8'))['documents']
    view=MeasurementView()
    ev=view.get_event(TOPIC)
    f=ev.facts
    definitions=[
      ('facts_scale','评论规模与微博来源',f"样本评论总量n_comments为{ev.n_comments}，涉及微博条数n_weibo为{int(f['n_weibo'])}，单微博讨论深度comments_per_weibo为{f['comments_per_weibo']:.4f}。仅描述采集样本规模，不代表全网热度。"),
      ('facts_likes','点赞分布与高赞共鸣',f"评论点赞总量like_sum为{f['like_sum']}，平均点赞like_mean为{f['like_mean']}，最高点赞like_max为{f['like_max']}。高赞评论比例high_like_ratio为{f['high_like_ratio']}，零赞比例zero_like_ratio为{f['zero_like_ratio']}。点赞反映互动，不直接等于负面情绪。"),
      ('facts_users','用户粉丝结构与大V参与',f"用户构成指标包含平均粉丝fans_mean={f['fans_mean']}，粉丝中位数fans_median={f['fans_median']}，粉丝九十分位fans_p90={f['fans_p90']}，大V参与比例big_v_ratio={f['big_v_ratio']}。粉丝量用于描述参与账号结构，不作为身份事实的证明。"),
      ('facts_time','历史讨论日期跨度与峰值集中',f"观测开始{ev.t_start}，结束{ev.t_end}，讨论时间跨度span_days={f['span_days']}，活跃天数active_days={f['active_days']}，日峰值集中比例peak_ratio={f['peak_ratio']}。全历史聚合不等于当前实时趋势，也不直接证明道歉引起情绪改变。"),
      ('facts_geo','IP属地类别与地域统计口径',f"n_provinces={int(f['n_provinces'])}，表示清洗后的IP属地类别数量，可含境外、未知等记录，不等于中国省级地区数。IP属地也不等于事件发生地；地区分布不能代表实际受影响人群。"),
      ('model_pipeline','预测流水线预处理与训练推理一致性','本地数值预测用scikit-learn Pipeline，将缺失值中位数填补、偏态字段log1p和标准化放入训练折内拟合。持久化模型保留特征顺序与变换字段，推理复用同一流水线。此文档不含当前事件预测值或实测标签。'),
      ('model_selection','模型候选与交叉验证选型','模型候选包括均值、Ridge、随机森林和GradientBoosting，使用训练集五折交叉验证MAE选型；独立随机留出事件不参与调参或选型。随机事件划分不能等同未来时间段外推验证。此文档不含事件真值。'),
      ('access_policy','事实标签隔离与工具权限','MeasurementView提供可观测事实，BenchmarkView仅用于本地评测的目标标签。工具执行时限制角色允许的工具集合。这是接口逻辑隔离，并非物理数据库隔离。模型预测必须标注为估计，不得冒充实测情感比例。'),
      ('collection_scope','数据采集来源与历史样本边界','本项目输入是已有微博历史评论资料。早期README记载Selenium采集流程，但本轮没有完整原始采集日志可核验。对既有情感分数按正、零、负聚合，不等于人工逐条标注。公开报道摘要与评论样本属于不同来源，不能互换统计口径。')]
    for ident,title,content in definitions:
        local='psyagent/modeling.py' if ident.startswith('model_') else 'psyagent/data.py' if ident=='access_policy' else 'docs/数据来源与更新策略.md' if ident=='collection_scope' else 'runs/agg/events_master.csv'
        docs.append({'doc_id':ident,'topic':TOPIC,'title':title,'url':f'project://{local}#{ident}',
          'local_path':local,
          'publisher':'本项目可核验的数据/代码说明','source_group':'local_project','published_at':'2026-10-17',
          'evidence_kind':'local_observation_or_method','capture_method':'由真实事实字段或现有代码说明生成；project://表示项目内文件，请使用local_path核验','content':content})
    # Queries/relevance are specified before any ranking is calculated. No test-based tuning.
    raw=[
      ('dev01','现场观众采访和演唱会互动背景',['news_dingduan_20231211'],'用于核对材料中受访者来源'),
      ('dev02','评论样本有多少条，来自多少微博',['facts_scale'],'规模口径'),
      ('dev03','为什么模型预处理需要折内拟合',['model_pipeline'],'流水线机制'),
      ('dev04','IP属地类别为什么不是省级地区数',['facts_geo'],'地域口径'),
      ('test01','哪篇报道通过采访了解郑州演唱会现场互动',['news_dingduan_20231211'],'只有顶端新闻材料说明现场采访'),
      ('test02','河南媒体对公众人物言行责任的回应由哪篇报道介绍',['news_nbd_20231211'],'每日经济新闻摘要介绍河南媒体回应'),
      ('test03','哪份评论以媒介素养分析公共场景的表达责任',['comment_zjrb_20231213'],'浙江日报评论独有媒介素养观点'),
      ('test04','核对评论总量、涉及微博条数和单微博讨论深度',['facts_scale'],'三个字段在规模卡片中'),
      ('test05','高赞比例、零赞比例和最高点赞应查看什么资料',['facts_likes'],'互动分布字段'),
      ('test06','想了解参与账号影响力和粉丝中位数',['facts_users'],'用户构成字段'),
      ('test07','历史讨论从何时开始、何时结束，峰值是否集中',['facts_time'],'时间范围与峰值指标'),
      ('test08','为什么不能把属地统计解释为事件发生地或省份数量',['facts_geo'],'IP口径限制'),
      ('test09','缺失值填补、对数变换和标准化如何保证训练推理一致',['model_pipeline'],'预处理实现'),
      ('test10','Ridge与树模型如何比较，独立留出集能否参与选型',['model_selection'],'候选模型与选型规则'),
      ('test11','Agent为什么不能读取目标真值，如何限制工具权限',['access_policy'],'视图与权限边界'),
      ('test12','历史评论如何获得，情绪标签是否由人工逐条标注',['collection_scope'],'数据与标签来源'),
      ('test13','核对事件规模和点赞互动，应合并哪些资料',['facts_scale','facts_likes'],'跨规模与互动两份材料'),
      ('test14','解释IP分布与讨论时间，需要哪些统计资料',['facts_geo','facts_time'],'时空两份资料'),
      ('test15','比较模型选型规则和预处理流程',['model_selection','model_pipeline'],'训练两份资料'),
      ('negative01','鲸鱼声纹识别',[],'当前语料无该主题'),
      ('negative02','木星大气成分',[],'当前语料无该主题'),
      ('negative03','胰岛素泵维修',[],'当前语料无该主题')]
    queries=[{'query_id':i,'split':'dev' if i.startswith('dev') else 'negative' if i.startswith('negative') else 'test',
              'query':q,'topic':TOPIC,'relevant_doc_ids':r,'rationale':why} for i,q,r,why in raw]
    (out/'corpus.json').write_text(json.dumps({'documents':docs},ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'queries.json').write_text(json.dumps(queries,ensure_ascii=False,indent=2),encoding='utf-8')
    return queries


def evaluate(index,queries,method):
    rows=[]
    for q in queries:
        rank=index.rank(q['query'],q['topic'],method=method)
        ids=[c['doc_id'] for c in rank]
        gold=set(q['relevant_doc_ids'])
        first=next((i for i,d in enumerate(ids,1) if d in gold),None)
        rows.append({**q,'ranking':ids,'scores':[c['score'] for c in rank],
          'recall_at_3':len(set(ids[:3])&gold)/len(gold) if gold else None,
          'reciprocal_rank':1/first if first else 0.0,'rr_at_3':1/first if first and first<=3 else 0.0,
          'negative_correct':not ids if not gold else None})
    test=[r for r in rows if r['split']=='test']
    return {'method':method,'n_test':len(test),'recall_at_3':sum(r['recall_at_3'] for r in test)/len(test),
            'mrr':sum(r['reciprocal_rank'] for r in test)/len(test),
            'mrr_at_3':sum(r['rr_at_3'] for r in test)/len(test),
            'negative_accuracy':sum(r['negative_correct'] for r in rows if r['split']=='negative')/3,
            'per_query':rows}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/evaluation/retrieval_20261017')
    args=ap.parse_args()
    out=args.out_dir
    if (out/'manifest.json').exists():
        ap.error('使用新目录，禁止覆盖冻结评测')
    out.mkdir(parents=True,exist_ok=True)
    socket.socket=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('离线评测禁止网络'))
    queries=build_suite(out)
    manifest={'created_at':datetime.now(timezone.utc).isoformat(),'status':'frozen_before_ranking',
      'corpus_sha256':digest(out/'corpus.json'),'queries_sha256':digest(out/'queries.json'),
      'method_source_sha256':digest(PROJECT_ROOT/'psyagent/rag.py'),'api_calls':0,
      'scope':'single-event source-grounded internal sanity suite; annotations written for this evaluation, not independently double-annotated',
      'k':3,'mrr_definition':'mean reciprocal first relevant document rank over the entire candidate ranking, excluding no-answer queries',
      'baseline':'same tokenizer/chunks/filters/doc-dedup; unique matching bigram keyword overlap vs BM25 TF/IDF/length weighting',
      'tuning':'none after ranking; dev queries diagnostic only'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(PROJECT_ROOT/'psyagent/rag.py',out/'rag_source.py')
    idx=EvidenceIndex(out/'corpus.json')
    results=[evaluate(idx,queries,m) for m in ['keyword_overlap','bm25']]
    baseline,bm25=results
    delta={'recall_at_3_pp':100*(bm25['recall_at_3']-baseline['recall_at_3']),
           'mrr_delta':bm25['mrr']-baseline['mrr']}
    (out/'scores.json').write_text(json.dumps({'results':results,'delta':delta},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 检索小规模评测','',f'语料：{len(idx.documents)}文档/{len(idx.chunks)}分块；15个计分查询、4个诊断查询、3个无答案查询；API调用0。',
      '候选语料包含3份既有公开报道摘要及9份真实统计/方法卡片；不是12份独立新闻。原3份资料库保持原样。','',
      '| 方法 | Recall@3 | MRR（全候选排名） | MRR@3 | 无答案正确率 |','|---|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['method']} | {r['recall_at_3']:.4f} | {r['mrr']:.4f} | {r['mrr_at_3']:.4f} | {r['negative_accuracy']:.4f} |")
    lines += ['',f"BM25相对基线：Recall@3变化{delta['recall_at_3_pp']:+.2f}个百分点，MRR变化{delta['mrr_delta']:+.4f}。",
      '结果仅适用于本轮单事件内部资料集。标注依据已逐题记录，未经过独立人工复标；不能代表生产检索准确率或真实开放域查询。',
      '正样本查询才进入Recall/MRR；无答案题单列，不将其RR=0混入主指标。完整排名、逐题得分、语料与源码哈希均保留。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest.update(status='completed',documents=len(idx.documents),chunks=len(idx.chunks))
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'results':[{k:v for k,v in r.items() if k!='per_query'} for r in results],'delta':delta,'out':str(out)},ensure_ascii=False))


if __name__=='__main__':
    main()
