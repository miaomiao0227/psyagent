"""Summarize actual results and refresh the credential-free HR demo snapshot."""
import hashlib
import html
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT,LLMConfig
from psyagent.data import MeasurementView
from psyagent.demo import predict_sentiment


def main():
    root=PROJECT_ROOT
    retrieval=root/'runs/evaluation/retrieval_v2_20261017'
    paired=root/'runs/evaluation/collaboration_v2_20261017'
    out=root/'runs/evaluation/upgrade_v2_20261017'
    out.mkdir(exist_ok=True)
    search=json.loads((retrieval/'scores.json').read_text(encoding='utf-8'))
    scores=json.loads((paired/'scores.json').read_text(encoding='utf-8'))
    projected=json.loads((paired/'offline_projection.json').read_text(encoding='utf-8'))
    pool=json.loads((paired/'allocation_ledger.json').read_text(encoding='utf-8'))
    assert pool['requests']==18 and pool['tokens']==18472
    response_files=list(paired.glob('*/*_response.json'))
    parsed=sum(isinstance(json.loads(json.loads(p.read_text(encoding='utf-8'))['choices'][0]['message']['content']),dict) for p in response_files)
    single=next(s for s in scores['summaries'] if s['strategy']=='single')
    multi=next(s for s in scores['summaries'] if s['strategy']=='collaborative')
    improvement=(single['mae']-multi['mae'])/single['mae']
    tasks=json.loads((paired/'tasks_local_gold.json').read_text(encoding='utf-8'))
    local=[]
    for task_id,task in tasks.items():
        prediction=predict_sentiment(MeasurementView(),task['meta']['topic'])
        assert not prediction['in_training_set']
        local.append({'task_id':task_id,'prediction':prediction['value'],'absolute_error':abs(prediction['value']-task['true_value']),
                      'not_in_training':True})
    snapshots=root/'runs/embedding_models/models--Qdrant--bge-small-zh-v1.5/snapshots'
    model_dirs=[p for p in snapshots.iterdir() if p.is_dir()]
    model_dir=next(p for p in model_dirs if (p/'model_optimized.onnx').exists())
    model_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model_dir.iterdir() if p.is_file()}
    summary={'retrieval':[{k:v for k,v in s.items() if k!='per_query'} for s in search['results']],
      'live_pair_summaries':scores['summaries'],'single_vs_collaborative_common_tasks':2,
      'mae_relative_improvement':improvement,'tier_accuracy_gain':0,
      'live_json_parse':{'valid':parsed,'total':len(response_files)},
      'post_fix_offline_projection':projected['summaries'],'post_fix_fresh_api_run':False,
      'requests':18,'tokens':18472,'local_model_same_tasks':local,
      'embedding':{'model':'BAAI/bge-small-zh-v1.5','dimensions':512,'revision':model_dir.name,'file_hashes':model_hashes},
      'tests':{'new_v2_offline':9,'existing_rag':8,'pip_check':'passed'},
      'model_decision':'Keep existing DeepSeek pending a larger blind comparison; no OpenAI/Kimi comparison was performed.'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 语义检索与真实协作升级结果','',
      '## 本轮修改','',
      '- 本地BGE-small-zh-v1.5 512维向量＋中文BM25＋固定RRF(k=60)，不使用付费embedding。',
      '- 检索池扩大为20事件、123文档（120份真实统计卡＋3份公开摘要）；4个开发事件与16个测试事件隔离，64条计分查询，全部事件混合候选。',
      '- 新协作：两位研究角色独立读事实→共享发现供综合角色使用→独立Critic→条件修订；保留原ReAct和原五角色配置。',
      '- JSON输出模式＋字段/类型/分位档位校验；六组独立预留配额与输入容量预检，不借用后续组额度。','',
      '## 检索实测','',
      '| 方法 | Recall@3 | MRR |','|---|---:|---:|']
    for s in search['results']:
        lines.append(f"| {s['method']} | {s['recall_at_3']:.2%} | {s['mrr']:.4f} |")
    lines+=['','混合检索Recall@3相对BM25增加9.38个百分点；向量检索MRR最高。关键词重合基线的Recall@3与混合相同，不宣称混合全面领先。',
      '标注按真实来源字段规则生成，未独立人工复标；资料以聚合统计卡为主，不能称为123份独立新闻或开放域RAG测试。',
      '无答案阈值只在开发集拟合；拒答准确率必须与可回答接受率共同阅读，详见检索report.md。','',
      '## 真实配对验证','',
      '| 策略 | 有效数值覆盖率 | 分档准确率 | MAE |','|---|---:|---:|---:|']
    for s in scores['summaries']:
        lines.append(f"| {s['strategy']} | {s['coverage']:.0%} | {s['accuracy']:.0%} | {s['mae']:.5f} |")
    lines += ['',f'单Agent与协作多Agent在两题上均有效，MAE改善{improvement:.2%}，分档准确率没有提升。两题单次验证不是泛化或显著性证据。',
      f'真实调用18次、18472 tokens；18/18响应均可解析JSON。单Agent自检的一条数值/档位矛盾被严格校验拒绝，因此其MAE只覆盖一题，不能与两题MAE直接比较。',
      '随后把档位改为由预测值和公开P25/P75程序映射，并保留模型原始档位；已有响应离线重放后三组均有有效数值，分档准确率仍为0。',
      '这是离线协议修复验证，不是新增真实LLM运行。原始真实评分、响应与检查点均未覆盖。',
      '各策略实际推理量不同，单Agent自检对照只能辅助诊断，不能把差异完全归因角色分工。','',
      '## 是否更换聊天模型','',
      '暂不需要OpenAI/Kimi API。现有DeepSeek在JSON模式下已消除本轮语法解析失败，主要问题转为结构特征对情绪的可识别性和推断校准。',
      '数值任务优先使用已有、独立验证过的本地预测模型；LLM负责选择工具、解释与证据整合。只有在更大冻结测试集仍存在语义推理瓶颈时，才值得同题盲测另一个聊天模型。',
      '尚未执行跨模型对照，不能据此断言DeepSeek优于或劣于其他厂商。后续若对比，另行授权并在本地配置API，不在此次自动追加。','',
      '## 产物与重现','',
      '30_build_retrieval_v2.py：冻结扩展语料/问题；31_evaluate_hybrid.py：本地检索对比。',
      '32_paired_collaboration_eval.py --allow-api：真实验证入口，已有结果拒绝覆盖；重新执行会产生新调用，本轮不再运行。',
      '33_v2_offline_test.py：9项禁网回归；34_replay_projection.py：已有响应的离线档位校验。',
      '36_search_evidence.py：可重跑的本地检索演示，不调用聊天API。']
    report='\n'.join(lines)+'\n'
    (out/'report.md').write_text(report,encoding='utf-8')
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>语义检索与协作升级</title><style>body{max-width:1100px;margin:40px auto;padding:20px;background:#101b2d;color:#e2eafa;font:16px/1.8 system-ui}pre{white-space:pre-wrap}</style><h1>语义检索与协作升级</h1><pre>'+html.escape(report)+'</pre></html>',encoding='utf-8')
    pack=root/'HR_DEMO'
    for src,name in [(retrieval,'检索评测'),(paired,'协作评测'),(out,'汇总')]:
        shutil.copytree(src,pack/'06_语义检索与协作升级'/name,dirs_exist_ok=True)
    for name in ['hybrid_rag.py','collaboration.py','agentic_rag.py']:
        shutil.copy2(root/'psyagent'/name,pack/'app/psyagent'/name)
    for name in ['21_run_agentic_rag.py','30_build_retrieval_v2.py','31_evaluate_hybrid.py','32_paired_collaboration_eval.py',
                 '33_v2_offline_test.py','34_replay_projection.py','35_finalize_v2.py','36_search_evidence.py']:
        shutil.copy2(root/'scripts'/name,pack/'app/scripts'/name)
    for name in ['requirements-retrieval.txt']:
        shutil.copy2(root/name,pack/'app'/name)
    shutil.copytree(retrieval,pack/'app/runs/evaluation/retrieval_v2_20261017',dirs_exist_ok=True)
    shutil.copytree(root/'runs/retrieval_cache',pack/'app/runs/retrieval_cache',dirs_exist_ok=True)
    # Export just the selected model snapshot, not the duplicate HF blob cache or virtualenv.
    shutil.copytree(model_dir,pack/'app/runs/embedding_models/bge-small-zh-v1.5',dirs_exist_ok=True)
    (pack/'app/runs/embedding_models/模型来源.md').write_text('模型：BAAI/bge-small-zh-v1.5；MIT。\n原模型：https://huggingface.co/BAAI/bge-small-zh-v1.5\nONNX分发：https://huggingface.co/Qdrant/bge-small-zh-v1.5\n快照：'+model_dir.name+'\n文件哈希见06目录汇总summary.json。\n',encoding='utf-8')
    with (pack/'00_先看这里.md').open('a',encoding='utf-8') as f:
        f.write('\n最新升级见06_语义检索与协作升级/汇总/report.md；双击“本地语义检索.cmd”执行本地BGE混合检索，不调用聊天API。本包新增约90MB模型权重，便于离线演示。\n')
    cmd=r'''@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0app"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "DEMO_PY=python"
if exist "%~dp0app\.venv\Scripts\python.exe" set "DEMO_PY=%~dp0app\.venv\Scripts\python.exe"
if exist "D:\work try\psyagent\.venv\Scripts\python.exe" set "DEMO_PY=D:\work try\psyagent\.venv\Scripts\python.exe"
"%DEMO_PY%" scripts\36_search_evidence.py
if errorlevel 1 goto failed
if /I "%~1"=="--verify" exit /b 0
start "" "%~dp0app\runs\retrieval_demo\latest\index.html"
pause
exit /b 0
:failed
echo 本地检索未完成，请查看错误。
if /I "%~1"=="--verify" exit /b 1
pause
exit /b 1
'''
    (pack/'本地语义检索.cmd').write_text(cmd.replace('\n','\r\n'),encoding='utf-8')
    with (pack/'app/requirements-demo.txt').open('a',encoding='utf-8') as f:
        f.write('fastembed=='+importlib.metadata.version('fastembed')+'\nonnxruntime=='+importlib.metadata.version('onnxruntime')+'\n')
    note='\n## 语义检索与真实协作升级\n\n详情见`runs/evaluation/upgrade_v2_20261017/report.md`。新增BGE本地512维向量、RRF混合检索、20事件开发/测试隔离、共享研究发现的LangGraph协作与独立配额。真实2题×3策略18次调用/18472tokens，单与协作两组MAE为0.11609/0.11109，档位准确率均0。新增档位程序映射仅离线重放验证，不把该结果伪装为新API运行。原角色与历史实验保留。\n'
    with (root/'README.md').open('a',encoding='utf-8') as f:
        f.write(note)
    key=LLMConfig.api_key.encode()
    files=[p for p in pack.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    assert not key or not any(key in p.read_bytes() for p in files),'API key检出，停止交付'
    assert not any(p.name=='.env' for p in files)
    manifest=json.loads((pack/'manifest.json').read_text(encoding='utf-8'))
    manifest['dependencies'].update(fastembed=importlib.metadata.version('fastembed'),onnxruntime=importlib.metadata.version('onnxruntime'))
    manifest['files']={str(p.relative_to(pack)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.name!='manifest.json'}
    (pack/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(out/'report.md'),'json_parse':f'{parsed}/{len(response_files)}',
                      'mae_improvement':improvement,'requests':18,'tokens':18472,'local_model_same_tasks':local,
                      'package_mb':round(sum(p.stat().st_size for p in files)/1e6,2)},ensure_ascii=False))


if __name__=='__main__':
    main()
