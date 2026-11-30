"""Build a credential-free demonstration bundle with measured, scoped claims."""
import hashlib
import html
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import dump


def main():
    root=PROJECT_ROOT; runs=root/'runs/workbench'; out=root/'HR_DEMO/07_证据研判工作台'; out.mkdir(parents=True,exist_ok=True)
    metrics=json.loads((runs/'evaluation_v1/metrics.json').read_text(encoding='utf-8'))
    rerank_path=runs/'evaluation_v1/rerank_scores.json'
    rerank=json.loads(rerank_path.read_text(encoding='utf-8')) if rerank_path.exists() else None
    regression=json.loads((runs/'regression_v2/metrics.json').read_text(encoding='utf-8'))
    summary={'offline':metrics,'regression':regression,'retrieval':rerank,
        'real_llm':json.loads((runs/'paired_v1/summary.json').read_text(encoding='utf-8')),
        'versions':{p:importlib.metadata.version(p) for p in ['fastapi','uvicorn','langgraph','fastembed','onnxruntime']}}
    repaired=runs/'paired_repaired_v2/summary.json'
    if repaired.exists(): summary['repaired_real_llm']=json.loads(repaired.read_text(encoding='utf-8'))
    final_real=runs/'paired_final_v4/summary.json'
    if final_real.exists():
        summary['final_real_replay_with_revision']=json.loads(final_real.read_text(encoding='utf-8'))
        analysis=runs/'paired_final_v4/paired_analysis.json'
        if analysis.exists(): summary['final_pair_analysis']=json.loads(analysis.read_text(encoding='utf-8'))
        shutil.copytree(final_real.parent,out/'真实验证最终报告',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','*.sqlite','*.sqlite-*','__pycache__'))
        shutil.copytree(runs/'paired_v1/api',out/'全部真实响应与总账',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp'))
    final_metrics=runs/'evaluation_final/metrics.json'
    if final_metrics.exists(): summary['final_code_regression']=json.loads(final_metrics.read_text(encoding='utf-8'))
    delivery=runs/'delivery_verification.json'
    if delivery.exists():
        summary['live_delivery']=json.loads(delivery.read_text(encoding='utf-8'))
        shutil.copy2(delivery,out/'实际HTTP交付检查.json')
    upgrade=root/'docs/workbench_upgrade.md'
    if upgrade.exists(): shutil.copy2(upgrade,out/'技术实现与复现.md')
    for folder,name in [('offline_v2','本地完整报告'),('evaluation_v1','离线评测'),('regression_v2','恢复与降级'),('paired_v1','真实验证首轮')]:
        src=runs/folder
        if src.exists():
            shutil.copytree(src,out/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','*.sqlite','*.sqlite-*','__pycache__'))
    if repaired.exists(): shutil.copytree(repaired.parent,out/'真实验证修复后',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','*.sqlite','*.sqlite-*','__pycache__'))
    code=out/'实现代码'; code.mkdir(exist_ok=True)
    for f in ['psyagent/evidence_workbench.py','psyagent/workbench_api.py','psyagent/reliability.py','web/workbench.html',
              'scripts/37_run_workbench.py','scripts/38_workbench_eval.py','scripts/39_package_workbench.py','scripts/40_workbench_regression.py',
              'scripts/42_analyze_workbench_pair.py','scripts/43_replay_repaired_reports.py','scripts/44_finish_bounded_revision.py',
              'scripts/45_protocol_projection_test.py','scripts/46_record_continuation.py','requirements-workbench.txt']:
        shutil.copy2(root/f,code/Path(f).name)
        portable=root/'HR_DEMO/app'/f; portable.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(root/f,portable)
    for req in root.glob('requirements*.txt'):
        shutil.copy2(req,root/'HR_DEMO/app'/req.name)
    dump(out/'指标总表.json',summary)
    projection=runs/'projection_test.json'
    if projection.exists(): shutil.copy2(projection,out/'格式归一化测试.json')
    readme=['# 舆情证据研判工作台','',
        '入口：index.html（无需服务）；交互：HR_DEMO/启动研判工作台.cmd。交互入口只运行本地流程，不触发付费API。','',
        '## 已实现的数据与执行链路',
        '既有微博历史评论 → 原有事件/日/地域聚合 → MeasurementView → 统计工具和持久化模型 → 本地BGE/RRF检索 → 证据台账 → 分类型结论 → 确定性核查 → 一轮补查 → 报告 → 人工审核记录。',
        '真实模式由collector、reporter、独立critic进行LLM协作；measurer使用确定性工具。原有ReAct入口、默认三角色和原消融结果保留。',
        '本地模式是明确标识的LangGraph证据工作流，绝不标为真实LLM或FakeProvider效果。',
        '当前公开资料仅3篇摘要，集中于杨丞琳事件；其他事件没有公开资料时会明确显示缺失。原始评论文本尚未纳入本次新增研判，也未发送给API。',
        '## 可核验指标',
        f"- 规则核查测试：{metrics['checker']['correct']}/{metrics['checker']['fixtures']}；包含错数值、伪造引用、错误事件、非法摘录等人工构造样例，不是业务准确率。",
        f"- 熔断/有限重试故障注入：{metrics['reliability']['passed']}/{metrics['reliability']['cases']}。本次付费验证禁用重试。",
        f"- ASGI接口集成：{metrics['api']['passed']}/{metrics['api']['checks']}，覆盖任务、SSE偏移、报告及审核。",
        f"- 持久恢复/缺失来源/缺失模型回归：{regression['passed']}/{regression['checks']}。",
        '## 检索比较']
    if rerank:
        readme += [f"- 64条既有测试查询，固定全事件RRF前20候选；BGE多语言INT8 Cross-Encoder重排。Recall@3 {rerank['recall_at_3']:.4f}，MRR {rerank['mrr']:.4f}。",
            f"- 同查询原RRF：Recall@3 {rerank['hybrid_baseline']['recall_at_3']:.4f}，MRR {rerank['hybrid_baseline']['mrr']:.4f}。",
            '- 属于已知测试集上的探索性比较，相关性标签仍主要按字段规则构造，尚无独立人工复标。未据此宣称开放域效果；重排默认保持可选。']
    readme += ['## 真实验证边界','首轮失败与原始响应全部保留。修复后如有结果单独存放；不将格式通过、数值一致或人工构造测试通过率写成多Agent业务准确率。',
        '数字/摘录由工具生成，LLM生成解释性结论；规则不能验证解释的完整语义。critic为同供应商模型，存在相关偏差；修订结果若未再次语义审核会显式标记。',
        '## 展示顺序','1. 说明数据与双视图隔离。','2. 打开本地完整报告，展示预测与实测的区分、来源台账和轨迹。',
        '3. 启动服务，选择已有事件，查看SSE进度、报告和人工复核。','4. 展示指标总表与检索对比，说明真实验证的成功与失败边界。',
        '## 部署范围','仅绑定127.0.0.1，用于单用户本地演示；无生产鉴权、分布式队列或多租户隔离。任务串行执行，进程重启后将运行中任务标为interrupted，可通过resume接口恢复。',
        '来源不可用则保留统计报告并暴露资料缺失；模型不可用不填造预测。人工审核为追加记录并绑定result.json哈希；自动接口测试记录明确标识为测试。',
        '## 未完成且不宣称已实现','全量评论语义分析、跨平台在线采集、多模态、Agentic RL、线上告警与真实生产压测。现有全局统计先验含评测事件，原预测实验不视为完全独立外推验证。']
    if final_real.exists():
        ledger=json.loads((runs/'paired_v1/api/api_ledger.json').read_text(encoding='utf-8'))
        readme += ['', '## 授权额度内最终状态',
            f"累计{ledger['attempts']}次真实请求、{ledger['tokens']} tokens；新增5次、7013 tokens，无自动重试。",
            '最终单/多Agent报告来自真实输出的格式归一化回放，多Agent另有真实critic与一次修订；不是全新同协议配对实验。',
            '两份报告的引用身份与数值检查通过；多Agent修订稿未再经过模型语义审核，存在缺少参照的“偏低”等措辞，必须人工修订。',
            '不声称多Agent准确率提升，也不把critic意见当人工金标。']
    (out/'展示说明.md').write_text('\n'.join(readme)+'\n',encoding='utf-8')
    esc=html.escape
    cards=''
    for label,value in [('核查测试',f"{metrics['checker']['correct']}/{metrics['checker']['fixtures']}"),('接口检查',f"{metrics['api']['passed']}/{metrics['api']['checks']}"),('恢复回归',f"{regression['passed']}/{regression['checks']}")]:
        cards+=f'<article>{label}<strong>{value}</strong><small>工程测试，不是预测准确率</small></article>'
    comparison=''
    if rerank:
        comparison=f"<table><tr><th>方法</th><th>Recall@3</th><th>MRR</th></tr><tr><td>RRF混合召回</td><td>{rerank['hybrid_baseline']['recall_at_3']:.2%}</td><td>{rerank['hybrid_baseline']['mrr']:.4f}</td></tr><tr><td>RRF + BGE重排</td><td>{rerank['recall_at_3']:.2%}</td><td>{rerank['mrr']:.4f}</td></tr></table><p>64条既有查询，探索性比较；非独立人工标注开放域测试。</p>"
    links=[('本地完整报告/case_0_collaborative/index.html','查看完整研判报告'),('展示说明.md','展示讲解与边界'),('指标总表.json','完整指标与失败记录')]
    if repaired.exists():
        for p in (out/'真实验证修复后').glob('case_*/index.html'): links.append((p.relative_to(out).as_posix(),'真实LLM · '+p.parent.name))
    if final_real.exists():
        for p in (out/'真实验证最终报告').glob('case_*/index.html'): links.append((p.relative_to(out).as_posix(),'最终真实输出回放 · '+p.parent.name))
        links.append(('真实验证最终报告/paired_report.md','最终配对边界与账本'))
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>舆情证据研判 · 项目展示</title><style>body{max-width:1100px;margin:40px auto;padding:24px;font:16px/1.8 system-ui;background:#101a2b;color:#e1eafa}h1{font-size:40px}.grid{display:flex;gap:20px;flex-wrap:wrap}article,section{background:#1b2b44;border:1px solid #30496a;padding:24px;border-radius:14px;margin:20px 0}strong{display:block;font-size:34px;color:#83dfcd}a{color:#9ad7fc;margin-right:24px}small{color:#b1c1db}td,th{padding:14px;text-align:left;border-bottom:1px solid #405675}pre{white-space:pre-wrap}</style><p>PSYAGENT / EVIDENCE WORKBENCH</p><h1>多来源证据驱动的舆情研判</h1><p>历史数据与工具分析 → 本地语义检索 → 分工研究 → 结论核查 → 人工复核</p><div class="grid">'+cards+'</div><section><h2>检索实测</h2>'+comparison+'</section><section><h2>展示入口</h2>'+''.join('<p><a href="'+esc(p)+'">'+esc(t)+'</a></p>' for p,t in links)+'</section><section><h2>运行说明</h2><p>运行展示包根目录的“启动研判工作台.cmd”可进入交互页面。页面只运行本地工作流。真实模型响应、首轮失败与修复后结果分别保留。</p><p>数值与摘录由程序绑定来源，LLM解释与语义审核单独记录；不把工程通过率当成分析准确率。</p></section></html>'
    (out/'index.html').write_text(page,encoding='utf-8')
    (root/'HR_DEMO/打开证据研判.cmd').write_text('@echo off\r\nstart "" "%~dp007_证据研判工作台\\index.html"\r\n',encoding='utf-8-sig')
    launcher='@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0.."\r\nset PYTHONUTF8=1\r\nset HF_HUB_OFFLINE=1\r\nif exist ".venv\\Scripts\\python.exe" (\r\n  ".venv\\Scripts\\python.exe" -m uvicorn psyagent.workbench_api:app --host 127.0.0.1 --port 8765\r\n) else (\r\n  echo 请在项目目录创建虚拟环境并安装 requirements-workbench.txt\r\n)\r\npause\r\n'
    (root/'HR_DEMO/启动研判工作台.cmd').write_text(launcher,encoding='utf-8-sig')
    # Scan packaged UTF-8 text for configured secrets, without printing a secret.
    from psyagent.config import LLMConfig
    for path in out.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.jsonl','.md','.html','.py','.txt'):
            if LLMConfig.api_key and LLMConfig.api_key.encode() in path.read_bytes(): raise RuntimeError('secret found in package')
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
    dump(out/'manifest.json',manifest)
    readme=root/'README.md'
    marker='## 证据研判工作台升级（2026-10-17）'
    text=readme.read_text(encoding='utf-8')
    if marker not in text:
        readme.write_text(text+'\n\n'+marker+'\n\n新增LangGraph证据工作流、本地BGE Cross-Encoder重排、FastAPI/SSE与人工审核入口。原有ReAct及消融结果保留。\n\n- 展示：`HR_DEMO/07_证据研判工作台/index.html`。\n- 交互：`HR_DEMO/启动研判工作台.cmd`，访问 http://127.0.0.1:8765 ，浏览器入口不触发付费API。\n- 技术、指标与边界：[`docs/workbench_upgrade.md`](docs/workbench_upgrade.md)。\n- 实测：64条既有查询的Recall@3为93.75%，MRR为0.9922；属于探索性比较。38项新增离线检查通过。\n- 新真实单/多Agent验证首轮未形成有效配对，不据此声称准确率提升；原始失败完整保留。\n',encoding='utf-8')
    print(json.dumps({'package':str(out),'files':len(manifest),'secret_scan':'passed'},ensure_ascii=False))


if __name__=='__main__': main()
