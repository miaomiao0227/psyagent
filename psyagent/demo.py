"""Deterministic business workflow. Real data/model; no network or fake LLM."""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import PROJECT_ROOT, DataConfig
from .data import MeasurementView, TARGET_FIELDS
from .tools import registry, ToolRegistry

MODEL_DIR = PROJECT_ROOT / 'runs/analysis/offline_20261017/baselines'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_sentiment(view, topic, model_dir=None):
    """Only observable features enter the persisted training pipeline."""
    import joblib
    import pandas as pd
    directory = Path(model_dir) if model_dir else MODEL_DIR
    mp = directory / 'neg_ratio.joblib'
    meta_path = directory / 'neg_ratio.meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    features = meta['feature_names']
    if meta['target'] != 'neg_ratio' or set(features) & set(TARGET_FIELDS):
        raise ValueError('模型目标/特征校验失败，拒绝推理')
    if set(features) - set(view.fact_columns):
        raise ValueError('模型需要的特征不属于事实视图')
    ev = view.get_event(topic)
    if ev.n_comments < meta.get('min_comments', 30):
        raise ValueError('评论不足30条，超出模型训练适用范围')
    model = joblib.load(mp)  # Only load the project's trusted, local artifact.
    value = float(model.predict(pd.DataFrame([{f: ev.facts.get(f, float('nan')) for f in features}]))[0])
    if not math.isfinite(value):
        raise ValueError('模型返回非有限数值')
    split = json.loads((directory / 'split_topics.json').read_text(encoding='utf-8'))
    in_train = topic in split['train']
    return {'kind': 'model_prediction', 'target': 'neg_ratio',
            'raw_prediction': value, 'value': min(1.0, max(0.0, value)),
            'model': meta['model_name'], 'model_sha256': sha256(mp),
            'trained_at': meta['trained_at'], 'in_training_set': in_train,
            'holdout_mae': meta['metrics']['holdout']['mae'],
            'note': '模型估计，不是实测标签；MAE是历史随机留出集平均误差，不是本事件置信区间。'
                    + ('本事件在训练集中，仅演示推理流程。' if in_train else '本事件未参与模型训练。')}


def demo_registry(model_dir=None):
    # Separate registry: do not alter the original nine tools or role permissions.
    tools = ToolRegistry()
    for name in registry.names():
        tools._tools[name] = registry.get(name)
    tools.register('predict_sentiment', '使用本地模型估计消极评论占比；不是实测标签。',
                   {'type': 'object', 'properties': {'topic': {'type': 'string'}}, 'required': ['topic']},
                   category='本地预测')(lambda view, topic: predict_sentiment(view, topic, model_dir))
    return tools


def route(task, question=''):
    if task != 'auto':
        return task
    if any(k in question for k in ('综合', '报告', '分析')):
        return 'report'
    if any(k in question for k in ('预测', '估计', '负面', '消极')):
        return 'predict'
    return 'facts'


def run_workflow(topic, task='report', question='', model_dir=None):
    view = MeasurementView()
    if not view.has_topic(topic):
        hits = difflib.get_close_matches(topic, view.topics(), n=5, cutoff=.2)
        raise ValueError('数据中没有该事件。候选：' + '；'.join(hits))
    selected = route(task, question)
    if selected not in ('facts', 'predict', 'report'):
        raise ValueError('未知任务类型')
    plan = ['get_event_profile']
    if selected in ('predict', 'report'):
        plan += ['predict_sentiment']
    if selected == 'report':
        plan += ['analyze_temporal', 'analyze_geography']
    tools = demo_registry(model_dir)
    started = time.perf_counter()
    trace, outputs = [], {}
    for tool in plan:
        at = time.perf_counter()
        result = tools.call(tool, view, {'topic': topic}, allowed_tools=plan)
        outputs[tool] = result.to_dict()
        trace.append({'stage': tool, 'arguments': {'topic': topic}, 'ok': result.ok,
                      'error': result.error, 'elapsed_ms': round((time.perf_counter()-at)*1000, 2),
                      'source': 'persisted_local_model' if tool == 'predict_sentiment' else 'historical_aggregate_data'})
    if not outputs['get_event_profile']['ok']:
        raise RuntimeError(outputs['get_event_profile']['error'])
    degraded = [t['stage'] for t in trace if not t['ok']]
    return {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
            'topic': topic, 'task': selected, 'question': question,
            'mode': 'offline_rule_routed_workflow', 'status': 'degraded' if degraded else 'completed',
            'api_calls': 0, 'llm_tokens': 0, 'report_generator': 'deterministic_template',
            'data_sha256': sha256(DataConfig.events_master()), 'outputs': outputs,
            'trace': trace, 'degraded_stages': degraded,
            'elapsed_ms': round((time.perf_counter()-started)*1000, 2),
            'limitations': ['历史数据分析，不是实时预警。', '不含外部新闻检索、RAG或多模态证据。',
                            '本次未运行LLM或多Agent；已有真实多Agent实验另见实验报告。',
                            '预测不等于情绪实测，不支持因果解释。']}


def markdown(result):
    p = result['outputs']['get_event_profile']['data']
    lines = ['# PsyAgent 舆情分析报告', '', f"事件：{result['topic']}",
             f"运行状态：{result['status']}；模式：本地规则路由＋持久化模型＋模板报告；API 调用：0。", '',
             '## 可观测事实', f"- 评论数：{p['n_comments']:,}；规模：{p['size_tier']}",
             f"- 数据时间范围：{p['t_start']} 至 {p['t_end']}",
             '- 来源：runs/agg/events_master.csv，经 MeasurementView 与 get_event_profile 读取。']
    pred = result['outputs'].get('predict_sentiment')
    if pred and pred['ok']:
        d = pred['data']
        lines += ['', '## 模型预测', f"- 消极评论占比估计：{d['value']:.2%}。模型：{d['model']}。",
                  f"- 独立随机留出573事件 MAE：{d['holdout_mae']:.5f}。", '- ' + d['note']]
    temporal = result['outputs'].get('analyze_temporal', {})
    if temporal.get('ok'):
        d = temporal['data']
        lines += ['', '## 时间分布', f"- 已记录讨论日数：{d['n_days_with_data']}；峰值日：{d['peak']['date']}，{d['peak']['n']:,}条。",
                  '- 来源：日聚合表，经 analyze_temporal 读取；仅描述历史讨论量。']
    geography = result['outputs'].get('analyze_geography', {})
    if geography.get('ok'):
        d = geography['data']
        top = '；'.join(f"{v['province']} {v['n']:,}条" for v in d['top_provinces'][:3])
        lines += ['', '## 地域分布', f"- 有属地记录的评论：{d['total_comments_with_ip']:,}条；覆盖{d['n_provinces']}个属地。",
                  '- 前三个属地：' + top, '- 来源：地域聚合表，经 analyze_geography 读取；IP属地不等于事件发生地。']
    lines += ['', '## 分析建议', '- 如需判断成因或核实事件事实，应补充可靠新闻/官方通报；当前统计和模型不能证明因果。',
              '- 模型值仅作人工复核的参考，不能据此直接作出处置判断。', '', '## 降级与局限']
    for name in result['degraded_stages']:
        lines.append(f"- {name} 未完成：{result['outputs'][name]['error']}；不填造替代结果。")
    lines += ['- ' + s for s in result['limitations']]
    lines += ['', '## 可追溯性', '- trace.jsonl：工具参数、状态、耗时和来源。',
              '- result.json：结构化结果、模型哈希和数据哈希。',
              f"- 数据 SHA256：{result['data_sha256']}"]
    return '\n'.join(lines) + '\n'


def save_run(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (out/'trace.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False)+'\n' for t in result['trace']), encoding='utf-8')
    report = markdown(result)
    (out/'report.md').write_text(report, encoding='utf-8')
    rendered = []
    for line in report.splitlines():
        if line.startswith('# '):
            rendered.append('<h2>' + html.escape(line[2:]) + '</h2>')
        elif line.startswith('## '):
            rendered.append('<h3>' + html.escape(line[3:]) + '</h3>')
        elif line:
            rendered.append('<p>' + html.escape(line) + '</p>')
    escaped = ''.join(rendered)
    facts = result['outputs']['get_event_profile']['data']
    rows = ''.join(f'<tr><td>{html.escape(v["meaning"])}<br><small>{html.escape(k)}</small></td><td>{v["value"]:,.4f}</td><td>{v["percentile"]}%</td></tr>' for k,v in facts['metrics'].items())
    traces = html.escape(json.dumps(result['trace'], ensure_ascii=False, indent=2))
    pred = result['outputs'].get('predict_sentiment', {})
    value = f"{pred['data']['value']:.1%}" if pred.get('ok') else '未提供'
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PsyAgent · 舆情分析演示</title><style>
body{margin:0;background:#0b1220;color:#dce5f5;font:16px/1.7 system-ui,"Microsoft YaHei"}main{max-width:1120px;margin:auto;padding:36px 24px}h1{font-size:38px;margin:8px 0}h2{color:#91daca}small,.muted{color:#a8b8d2}.badge{color:#7ee3c0}section,.card{background:#142035;border:1px solid #293c59;border-radius:14px;padding:22px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}.card strong{display:block;font-size:30px;color:#7ee3c0}.card{margin:0}button{background:#253e5e;color:white;border:0;padding:12px 20px;margin:4px;border-radius:8px;cursor:pointer}button[aria-selected=true]{background:#186d64}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.85 system-ui}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #2a3e5a;padding:10px}.panel[hidden]{display:none}footer{color:#a8b8d2;margin-top:20px}</style>
<main><small>PSYAGENT / EVIDENCE · TOOLS · PREDICTION</small><h1>舆情分析业务闭环</h1><p class="badge">真实历史数据 · 本地模型推理 · 本次 API 费用 ¥0</p><p>__TOPIC__</p>
<div class="grid"><div class="card">评论数量<strong>__COUNT__</strong></div><div class="card">消极占比 · 模型预测<strong>__VALUE__</strong></div><div class="card">执行状态<strong>__STATUS__</strong></div></div>
<p class="muted">本页展示一次实际本地运行；规则路由与模板报告，不代表本次运行了 LLM 或多 Agent。</p>
<nav><button aria-selected="true" data-tab="report">分析报告</button><button aria-selected="false" data-tab="facts">事实指标</button><button aria-selected="false" data-tab="trace">执行轨迹</button><button aria-selected="false" data-tab="project">项目与实验</button></nav>
<section id="report" class="panel"><article>__REPORT__</article></section><section id="facts" class="panel" hidden><h2>可观测事实</h2><p>百分位相对当前事件全集；目标标签不进入预测输入。</p><table><tr><th>指标</th><th>值</th><th>百分位</th></tr>__ROWS__</table></section>
<section id="trace" class="panel" hidden><h2>工具调用轨迹</h2><pre>__TRACE__</pre></section>
<section id="project" class="panel" hidden><h2>从数据到 Agent 的完整项目</h2><p>约426万条评论 → 3027事件 × 35列 → 双视图访问控制 → 9个原有工具 → 原生ReAct与多角色协作 → 20任务×5配置消融。</p><p>本次新增：独立本地预测工具、任务路由、报告生成与明确降级。原有多Agent入口和实验配置保留。</p><p>既有实验：多Agent并未稳定优于单Agent，且成本更高。因此采用按需路由作为后续方向，尚未证明新路由提升效果。</p><p>已选本地模型：训练2289事件，独立随机留出573事件，MAE 0.05953。其结果不等同于真实LLM性能。</p><p>待完成：证据RAG、LangGraph持久恢复、跨会话记忆、完整熔断、多模态。详细材料见展示包文档。</p></section>
<footer>先看报告，再看事实和轨迹。重新执行请使用展示包中的“重新运行演示.cmd”。页面不依赖互联网或第三方 CDN。</footer></main>
<script>document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('.panel').forEach(p=>p.hidden=p.id!==b.dataset.tab);document.querySelectorAll('[data-tab]').forEach(x=>x.setAttribute('aria-selected',String(x===b)));});</script></html>'''
    for key, val in {'TOPIC':html.escape(result['topic']), 'COUNT':f"{facts['n_comments']:,}", 'VALUE':value,
                     'STATUS':html.escape(result['status']), 'REPORT':escaped,'ROWS':rows,'TRACE':traces}.items():
        page = page.replace('__'+key+'__',val)
    (out/'index.html').write_text(page, encoding='utf-8')
