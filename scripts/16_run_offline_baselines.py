"""Offline, leakage-audited baselines and comparison on the 12 Agent estimation events."""
from __future__ import annotations
import argparse,hashlib,json,platform,sys,time,urllib.request
from datetime import datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupShuffleSplit
import joblib
from psyagent import modeling as M
from psyagent.data import TARGET_FIELDS
from psyagent.llm import parse_json_loose

def subset(ds,idx):
    return M.Dataset(ds.X.iloc[idx].reset_index(drop=True),ds.y.iloc[idx].reset_index(drop=True),ds.topic.iloc[idx].reset_index(drop=True),target=ds.target,min_comments=ds.min_comments,n_all=ds.n_all,n_kept=len(idx))

def metrics(y,p):
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),'n':len(y)}

def tier(v,lo,hi):return 'high' if v>=hi else 'low' if v<=lo else 'mid'

def main():
    def blocked(*a,**k):raise RuntimeError('Offline baseline forbids HTTP requests')
    urllib.request.urlopen=blocked
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--n-splits',type=int,default=5)
    args=ap.parse_args();src=args.experiment.resolve();out=args.out_dir.resolve()
    if (out/'baseline_results.json').exists():raise SystemExit('Use a new output directory')
    out.mkdir(parents=True,exist_ok=True);started=time.time()
    tasks=json.loads((src/'benchmark_tasks.json').read_text(encoding='utf-8'))
    estimates=[t for t in tasks if t['kind']=='estimation']
    old_topics={t['meta']['topic'] for t in estimates}
    ds=M.load_dataset('neg_ratio',min_comments=30)
    assert not (set(ds.feature_names)&set(TARGET_FIELDS))
    assert ds.topic.is_unique,'This experiment expects one row per event'
    assert set(old_topics)<=set(ds.topic)
    # Match the frozen public label-reference thresholds without changing old task tiers.
    quantiles=ds.y.quantile([.25,.75]);lo,hi=round(float(quantiles.iloc[0]),4),round(float(quantiles.iloc[1]),4)
    for t in estimates:assert tier(t['true_value'],lo,hi)==t['gold_answer']['tier']
    # Reserve 24 fresh events before model selection. Do not predict/evaluate them now.
    rng=np.random.default_rng(20261017);available=np.flatnonzero(~ds.topic.isin(old_topics))
    reserved=[]
    for label in ['high','mid','low']:
        pool=[int(i) for i in available if tier(float(ds.y.iloc[i]),lo,hi)==label]
        reserved.extend(rng.choice(pool,size=8,replace=False).tolist())
    reserved_topics=set(ds.topic.iloc[reserved]);remaining=np.array([i for i in available if i not in set(reserved)])
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    a,b=next(splitter.split(ds.X.iloc[remaining],ds.y.iloc[remaining],groups=ds.topic.iloc[remaining]))
    train_idx,test_idx=remaining[a],remaining[b]
    train,test=subset(ds,train_idx),subset(ds,test_idx)
    split={'train':train.topic.tolist(),'holdout':test.topic.tolist(),'old_agent_benchmark':sorted(old_topics),'reserved_future':sorted(reserved_topics)}
    for name,values in split.items():
        for other,other_values in split.items():
            if name!=other:assert not(set(values)&set(other_values)),(name,other)
    (out/'split_topics.json').write_text(json.dumps(split,ensure_ascii=False,indent=2),encoding='utf-8')
    cv_split=M.cv_splits(train,args.n_splits,42)
    assert all(not(set(train.topic.iloc[a])&set(train.topic.iloc[b])) for a,b in cv_split)
    folds=[{'fold':i,'train_topics':train.topic.iloc[a].tolist(),'validation_topics':train.topic.iloc[b].tolist()} for i,(a,b) in enumerate(cv_split)]
    (out/'cv_folds.json').write_text(json.dumps(folds,ensure_ascii=False,indent=2),encoding='utf-8')
    models={'Mean':DummyRegressor(strategy='mean'),'Median':DummyRegressor(strategy='median')}
    models.update({k:v for k,v in M.candidate_models().items() if k in ['Ridge','RandomForest','GradientBoosting']})
    for model in models.values():
        if 'n_jobs' in model.get_params():model.set_params(n_jobs=2)
    cv={}
    for name,model in models.items():
        print('CV_START',name,flush=True)
        cv[name]=M.cross_validate_model(model,train,n_splits=args.n_splits)
        print('CV_RESULT',name,cv[name],flush=True)
    # Fixed selection objective; never choose a winner by old benchmark or holdout results.
    selected=min(cv,key=lambda k:cv[k]['mae'])
    (out/'selection_lock.json').write_text(json.dumps({'selected':selected,'criterion':'minimum training-CV MAE','cv':cv,'locked_before_holdout_and_benchmark_prediction':True},ensure_ascii=False,indent=2),encoding='utf-8')
    old_idx=[int(np.flatnonzero(ds.topic.eq(t['meta']['topic']))[0]) for t in estimates]
    old=subset(ds,old_idx)
    results={};bench_predictions=[];holdout_predictions=[];fitted={}
    for name,model in models.items():
        pipe=M.train_pipeline(train,model);fitted[name]=pipe
        p=pipe.predict(test.X);bp=pipe.predict(old.X)
        results[name]={'training_cv':cv[name],'holdout':metrics(test.y,p),'same_12_agent_events':metrics(old.y,bp)}
        results[name]['same_12_agent_events']['tier_accuracy']=float(np.mean([tier(float(v),lo,hi)==t['gold_answer']['tier'] for v,t in zip(bp,estimates)]))
        for t,truth,pred in zip(estimates,old.y,bp):bench_predictions.append({'method':name,'task_id':t['task_id'],'topic':t['meta']['topic'],'truth':float(truth),'prediction':float(pred),'tier_pred':tier(float(pred),lo,hi),'tier_gold':t['gold_answer']['tier']})
        for topic,truth,pred in zip(test.topic,test.y,p):holdout_predictions.append({'method':name,'topic':topic,'truth':float(truth),'prediction':float(pred)})
    model_path=out/'neg_ratio.joblib';joblib.dump(fitted[selected],model_path)
    reloaded=joblib.load(model_path)
    assert np.allclose(reloaded.predict(test.X.head(20)),fitted[selected].predict(test.X.head(20)))
    meta={'target':'neg_ratio','model_name':selected,'feature_names':train.feature_names,'log_fields':M.LOG_FIELDS,
          'trained_at':datetime.now().isoformat(),'train_n':len(train),'train_topics_sha256':hashlib.sha256('\n'.join(train.topic).encode()).hexdigest(),
          'selection':'training-CV MAE only','metrics':results[selected],'benchmark_events_excluded':sorted(old_topics),'reserved_events_excluded':sorted(reserved_topics)}
    (out/'neg_ratio.meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    # Honest out-of-sample feature diagnostics on local holdout only (no retraining/tuning).
    importance=M.permutation_importance(reloaded,test,n_repeats=5,top_k=None)
    (out/'holdout_permutation_importance.json').write_text(json.dumps(importance,ensure_ascii=False,indent=2),encoding='utf-8')
    runs=[json.loads(x) for x in (src/'ablation_runs.jsonl').read_text(encoding='utf-8').splitlines()]
    agents={}
    for cfg in dict.fromkeys(r['config'] for r in runs):
        predictions=[];errs=[];tier_hits=0
        for r in runs:
            if r['config']!=cfg or r['task_id'] not in {t['task_id'] for t in estimates}:continue
            t=next(t for t in estimates if t['task_id']==r['task_id'])
            try:pr=parse_json_loose(r['final_answer']).get('prediction') or {}
            except Exception:pr={}
            value=pr.get('neg_ratio');valid=isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value) and 0<=value<=1
            if valid:errs.append(abs(float(value)-t['true_value']))
            tier_hits+=pr.get('tier')==t['gold_answer']['tier']
            predictions.append({'task_id':t['task_id'],'value':value if valid else None})
        agents[cfg]={'mae':float(np.mean(errs)) if errs else None,'numeric_n':len(errs),'numeric_coverage':len(errs)/len(estimates),'tier_accuracy':tier_hits/len(estimates),'predictions':predictions}
    # A common valid subset is supplementary, not a replacement for full-coverage reporting.
    common=set(t['task_id'] for t in estimates)
    for ag in agents.values():common&={r['task_id'] for r in ag['predictions'] if r['value'] is not None}
    common_mae={}
    for name in results:
        ps=[abs(p['prediction']-p['truth']) for p in bench_predictions if p['method']==name and p['task_id'] in common]
        common_mae[name]=float(np.mean(ps))
    for name,ag in agents.items():
        by_id={p['task_id']:p['value'] for p in ag['predictions']}
        common_mae[name]=float(np.mean([abs(by_id[t['task_id']]-t['true_value']) for t in estimates if t['task_id'] in common]))
    manifest={'api_calls_made':0,'data_sha256':hashlib.sha256(M.DataConfig.events_master().read_bytes()).hexdigest(),
              'benchmark_sha256':hashlib.sha256((src/'benchmark_tasks.json').read_bytes()).hexdigest(),
              'counts':{k:len(v) for k,v in split.items()},'features':train.feature_names,'target_fields_excluded':TARGET_FIELDS,
              'missing_feature_cells':int(ds.X.isna().sum().sum()),'cv_folds':args.n_splits,'seed':42,'reserved_seed':20261017,
              'reference_thresholds':{'P25':lo,'P75':hi},'python':platform.python_version(),
              'selected':selected,'selected_before_test':True,'model_reload_check':'PASS','elapsed_seconds':round(time.time()-started,2),
              'limitations':['historical Agent benchmark was used for earlier engineering iterations; comparison is diagnostic',
                             'random event holdout is not prospective temporal generalization',
                             'label tiers use the same public group prior as the existing Agent experiment',
                             'no LLM run on fresh holdout or reserved events; no claim about repaired Agent accuracy']}
    output={'manifest':manifest,'models':results,'agents_existing_predictions':agents,'common_valid_task_ids':sorted(common),'common_valid_mae':common_mae}
    (out/'baseline_results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(bench_predictions).to_csv(out/'benchmark_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(holdout_predictions).to_csv(out/'holdout_predictions.csv',index=False,encoding='utf-8-sig')
    future_tasks=[];future_gold=[]
    for i,idx in enumerate(reserved):
        topic=str(ds.topic.iloc[idx]);tid=f'reserved_{i:02d}'
        future_tasks.append({'task_id':tid,'kind':'estimation','meta':{'topic':topic},'question':f'请基于可观测事实估计事件「{topic}」的消极评论占比，给出数值、high/mid/low档位、置信度与证据。','primary_role':'measurer'})
        future_gold.append({'task_id':tid,'topic':topic,'true_value':float(ds.y.iloc[idx]),'tier':tier(float(ds.y.iloc[idx]),lo,hi)})
    (out/'reserved_validation_tasks.json').write_text(json.dumps(future_tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'reserved_validation_gold.json').write_text(json.dumps(future_gold,ensure_ascii=False,indent=2),encoding='utf-8')
    L=['# 本地无API基线验证','',f'模型仅在{len(train)}个事件上训练和交叉验证；独立留出{len(test)}个事件；旧Agent估计事件12个、未来预留事件24个均不参与训练或选型。',
       '',f'预先按训练CV MAE选中：**{selected}**。本轮API调用：0。','',
       '## 独立随机事件留出集','', '| 方法 | MAE | RMSE | R² |','|---|---:|---:|---:|']
    for name,r in results.items():
        m=r['holdout'];L.append(f"| {name} | {m['mae']:.5f} | {m['rmse']:.5f} | {m['r2']:.4f} |")
    L+=['','## 相同12个Agent事件（全部排除出本地模型训练与选型）','', '| 方法 | MAE | 数值覆盖率 | 分档准确率 |','|---|---:|---:|---:|']
    for name,r in results.items():
        m=r['same_12_agent_events'];L.append(f"| {name} | {m['mae']:.5f} | 100% | {m['tier_accuracy']:.1%} |")
    for name,m in agents.items():
        value='—' if m['mae'] is None else f"{m['mae']:.5f}"
        L.append(f"| 旧Agent/{name} | {value} | {m['numeric_coverage']:.1%} | {m['tier_accuracy']:.1%} |")
    L+=['','以上Agent结果是旧实验的离线复用，不是修改后Agent的效果。不要把本地模型在留出集上的MAE与Agent在12题上的MAE直接比较。',
        f'共同有效预测子集为{len(common)}题，辅助对比见baseline_results.json；不能代替全量覆盖率报告。',
        '', '## 防泄漏核验','',
        '- 特征只取可观测事实，不含目标标签；缺失值填补、log变换与标准化均在每个训练折内拟合。',
        '- 训练、随机留出、旧Agent事件、未来预留事件四者互斥；同事件不跨折。',
        '- 选型只用训练CV，留出集和12题结果不用于选择模型；模型重新加载后的预测一致。',
        '- 不覆盖runs/models下的旧模型，本轮模型独立保存在本目录。',
        '', '## 下一次需要API的工作（尚未执行）','',
        '先用少量新事件验证修复后的单Agent和按需多Agent；须用户再次授权API调用和费用。',
        'reserved_validation_tasks.json为24个预留事件的公开任务；gold单独存放且未提供给Agent。当前未对其做模型预测或LLM评测。',
        '', '局限：随机事件留出并非面向未来的时间切分；同义或相关话题仍可能跨集合；标签质量取决于原始情感测度。']
    (out/'baseline_report.md').write_text('\n'.join(L),encoding='utf-8')
    print(json.dumps({'api_calls_made':0,'counts':manifest['counts'],'selected':selected,'models':results,'common_valid_n':len(common),'elapsed_seconds':manifest['elapsed_seconds']},ensure_ascii=False,indent=2),flush=True)
    print('REPORT',out/'baseline_report.md',flush=True)

if __name__=='__main__':main()
