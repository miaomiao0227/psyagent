"""Small paired factual-reading ablation; never report it as report semantic accuracy."""
import argparse,hashlib,json,sys,random
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT
from psyagent.opinion_workflow import Session
from psyagent.opinion_case import analysis_dir,make_packet
from psyagent.storage import Store
from psyagent.evidence_workbench import dump

CONTRACT='输出JSON：{"facts":{"raw_rows":整数,"n_comments":整数,"n_sentiment_valid":整数,"negative_count":整数,"peak_date":"YYYY-MM-DD","peak_count":整数},"claims":[{"text":"不超过60字的解释","evidence_ids":["已有id"]}],"caveats":["说明情绪标签与立场的区别"]}。最多2条claim。facts仅从统计证据读取，不估计，不编造。'

def score(obj,gold,evidence):
    facts=obj.get('facts',{})
    accuracy=sum(type(facts.get(k)) is type(v) and facts.get(k)==v for k,v in gold.items())/len(gold)
    claims=obj.get('claims',[]);ids={e['id'] for e in evidence}
    citations=sum(isinstance(c,dict) and isinstance(c.get('evidence_ids'),list) and bool(c['evidence_ids']) and all(isinstance(x,str) and x in ids for x in c['evidence_ids']) for c in claims)/len(claims) if isinstance(claims,list) and claims else 0
    return {'facts_accuracy':accuracy,'citation_id_validity':citations,'n_error':0,
        'semantic_accuracy':None,'semantic_status':'requires independent human review'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=PROJECT_ROOT/'runs/report_v3/ablation_v1');a=p.parse_args()
    if (a.out/'manifest.json').exists():raise ValueError('do not overwrite experiment')
    a.out.mkdir(parents=True,exist_ok=True)
    topics=['日本核污染水排海正式开始','自证未偷拍仍遭曝光涉事女子已道歉']
    store=Store();tasks=[]
    for topic in topics:
        analysis=json.loads((analysis_dir(topic)/'analysis.json').read_text(encoding='utf-8'))
        packet,_=make_packet(analysis,store,a.out/(hashlib.sha256(topic.encode()).hexdigest()[:12]+'_sources.json'))
        # Add full exact descriptive counts; this is evidence, never a hidden prediction target.
        observation={k:analysis[k] for k in ['raw_rows','n_comments','n_sentiment_valid']}
        observation.update({'negative_count':analysis['sentiment']['negative']['n'],'peak_date':analysis['peak']['date'],'peak_count':analysis['peak']['n']})
        packet['evidence'].append({'id':'exact_descriptive_counts','text':json.dumps(observation,ensure_ascii=False)})
        tasks.append({'topic':topic,'packet':packet,'gold':observation})
    seeds=[42,43,44];configs=['single','single_self_review','collaborative']
    dump(a.out/'manifest.json',{'tasks':tasks,'configs':configs,'input_order_seeds':seeds,'temperature':0,'max_tokens':1400,
        'K':3,'model_sampling_seed_supported':False,'seed_scope':'local evidence order only; provider sampling seed not supported, strict seed-controlled acceptance pending',
        'primary_metric':'descriptive-fact reading accuracy, NOT sentiment prediction or semantic report accuracy',
        'failure_score':0,'bootstrap_iterations':10000,'CI':.95})
    session=Session(a.out/'api',max_calls=42,max_total_tokens=240000);runs=[]
    # Rotate config execution order by repeat to reduce time-order confounding.
    for repeat,seed in enumerate(seeds):
        for task in tasks:
            packet=json.loads(json.dumps(task['packet']));random.Random(seed).shuffle(packet['evidence'])
            order=configs[repeat:]+configs[:repeat]
            for config in order:
                row={'task':task['topic'],'config':config,'seed':seed,'repeat':repeat,'status':'running'}
                try:
                    if config=='collaborative':
                        first=session.ask('统计研究员',packet,max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                        independent=session.ask('反证研究员',packet,max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                        draft=session.ask('综合报告员',{**packet,'research':[first,independent]},max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                        answer=session.ask('独立核查员',{**packet,'draft':draft,'instruction':'核查并输出最终修正的facts和claims，不输出approved协议。'},max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                    else:
                        answer=session.ask('综合报告员',packet,max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                        if config=='single_self_review':answer=session.ask('综合报告员',{**packet,'draft':answer,'instruction':'自检并输出完整最终修正结果。'},max_tokens=1400,repeat_id=seed,contract=CONTRACT)
                    row.update({'status':'completed','answer':answer,**score(answer,task['gold'],packet['evidence'])})
                except Exception as exc:row.update({'status':'failed','error_type':type(exc).__name__,'facts_accuracy':0,'citation_id_validity':0,'n_error':1})
                runs.append(row)
                with (a.out/'runs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k!='answer'},ensure_ascii=False),flush=True)
    summary=[]
    complete=[t for t in topics if all(r['status']=='completed' for r in runs if r['task']==t)]
    for label,selected in [('all_tasks',topics),('all_config_success_subset',complete)]:
        if not selected:continue
        values={c:np.array([np.mean([r['facts_accuracy'] for r in runs if r['task']==t and r['config']==c]) for t in selected]) for c in configs}
        for c in configs:
            delta=values[c]-values['single'];rng=np.random.default_rng(42)
            boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
            pval=1.0 if np.allclose(delta,0) else float(wilcoxon(delta,alternative='two-sided').pvalue)
            effect=float(delta.mean()/delta.std(ddof=1)) if len(delta)>1 and delta.std(ddof=1)>0 else None
            summary.append({'table':label,'config':c,'n_tasks':len(selected),'n_seeds':0,'n_repeats':3,'mean':float(values[c].mean()),
                'std':float(values[c].std(ddof=1)) if len(selected)>1 else 0.,'mean_delta':float(delta.mean()),
                '95_ci':[float(x) for x in np.quantile(boot,[.025,.975])],'p':pval,'effect_size':effect,
                'n_error':sum(r['n_error'] for r in runs if r['task'] in selected and r['config']==c)})
    dump(a.out/'scores.json',{'metric':'facts_accuracy','rows':summary,'n_filtered_tasks':len(topics)-len(complete),
        'warning':'n<30，检验力不足；模型采样seed不可控，不满足严格seed配对验收；仅程序事实读取指标，语义质量待人工评议。'})
    lines=['# 新版小规模 Agent 配对验证','','事实读取任务，不是消极占比预测；K=3。seed只控制输入证据排序，不能控制DeepSeek采样。n<30，检验力不足。',
        '','| table | config | n_tasks | n_seeds | repeats | mean | std | mean Δ | 95% CI | p | effect_size | n_error |','|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|']
    for r in summary:lines.append('| '+' | '.join(str(r[k]) for k in ['table','config','n_tasks','n_seeds','n_repeats','mean','std','mean_delta','95_ci','p','effect_size','n_error'])+' |')
    (a.out/'report.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':main()
