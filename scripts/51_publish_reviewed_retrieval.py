"""Publish measured results by setting; no mixed denominators or factual promotion."""
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT


def main():
    root=PROJECT_ROOT; out=root/'results/human_review_20261017_01'
    manifest=json.loads((root/'data/eval/human_review_20261017_01/manifest.json').read_text(encoding='utf-8'))
    parts=[]; pages=[]; all_results={}
    esc=html.escape
    for setting in ('cross-event','same-event'):
        p=out/setting/'retrieval_metrics.json'; data=json.loads(p.read_text(encoding='utf-8'))
        all_results[setting]=data
        kw=next(m for m in data['metrics'] if m['retriever']=='keyword')
        bm=next(m for m in data['metrics'] if m['retriever']=='bm25')
        lines=['# '+setting+' 人工复核开发集检索评测','',
            f"k=3；seed=42；N=n_queries_approved={bm['n_queries_approved']}；MRR分母={bm['mrr_denominator']}。",
            f"独立执行ID：{data['metadata']['experiment_id']}。本表仅包含该setting与该次冻结执行的结果。",'',
            '| retriever | Recall@3 | MRR@3 | Recall 95% CI | MRR 95% CI |',
            '|---|---:|---:|---|---|']
        for m in (kw,bm): lines.append(f"| {m['retriever']} | {m['recall_at_k']:.2%} | {m['mrr_at_k']:.4f} | {m['bootstrap_95ci_recall']} | {m['bootstrap_95ci_mrr']} |")
        lines += ['',f"候选池：均值{bm['pool_size_mean']}，p10={bm['pool_size_p10']}，p90={bm['pool_size_p90']}。",
            f"gold/query均值：{bm['gold_per_query_mean']}；完整分布见retrieval_metrics.json。",
            f"随机1000次：Recall@3均值{bm['recall_random_baseline']:.2%}；p95={bm['recall_random_p95']:.2%}。",
            f"BM25相对keyword的绝对差：Recall {bm['delta_recall_vs_keyword']:.2%}，MRR {bm['delta_mrr_vs_keyword']:.4f}。",
            'keyword基线为完整问题字面子串，整句不出现在证据文本中会全部未命中；基线为0，不能计算相对百分比增长。',
            '人工标注来自同一评议者，且源于已观察的开发问题或待评对照问题；不能宣称为新盲测集。',
            '用户将本批query均标为抽取式；尚缺独立非抽取式改写对照，未满足完整EVAL_SPEC的全部验收项。',
            '样本较少，区间较宽；不由此推断开放域泛化或多Agent收益。']
        if bm['recall_at_k']>.90: lines += ['告警：候选池过小或 gold 标注过宽。不能只引用高分而省略候选池与随机基线。']
        lines += ['', '审计原文：同目录上级的对应setting.log；逐query排名见per_query.csv；无失败query被静默删除。']
        report='\n'.join(lines)+'\n'; (out/setting/'report.md').write_text(report,encoding='utf-8')
        rows=''.join('<tr><td>'+m['retriever']+'</td><td>'+f"{m['recall_at_k']:.2%}"+'</td><td>'+f"{m['mrr_at_k']:.4f}"+'</td><td>'+esc(str(m['bootstrap_95ci_recall']))+'</td><td>'+esc(str(m['bootstrap_95ci_mrr']))+'</td></tr>' for m in (kw,bm))
        pages.append('<section><h2>'+setting+'</h2><p>N='+str(bm['n_queries_approved'])+' · k=3 · seed=42 · 全部获批准query计入分母</p><table><tr><th>方法</th><th>Recall@3</th><th>MRR@3</th><th>Recall 95% CI</th><th>MRR 95% CI</th></tr>'+rows+'</table><p>候选池均值 '+str(bm['pool_size_mean'])+' · 随机Recall均值 '+f"{bm['recall_random_baseline']:.2%}"+'</p><a href="'+setting+'/report.md">查看该场景完整说明</a></section>')
    scope='<section><h2>评测设置</h2><p>人工复核开发集 · 中文二元词BM25与整句子串基线 · 不含LLM调用</p><p>两场景分别执行、分母分别报告；不计算合并分数。抽取式问题的独立改写对照仍待补齐。</p><details><summary>查看口径与复现说明</summary><p>所有结果由冻结数据实际计算。keyword采用完整query子串计数，基线为零时不报告相对增长。same-event高分伴随小候选池；cross-event排除query自身事件。人工报告修订未被当作检索或语义真值。</p></details></section>'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>人工复核检索评测</title><style>body{max-width:1150px;margin:40px auto;padding:24px;background:#f4f7fb;color:#20334c;font:16px/1.8 system-ui}h1{font-size:36px}section{background:white;border:1px solid #dbe4ef;padding:25px;margin:24px 0;border-radius:14px}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #dbe4ef;padding:10px}a{color:#17685f}summary{cursor:pointer}</style><p>PSYAGENT · RETRIEVAL EVALUATION</p><h1>人工复核后的检索结果</h1>'+''.join(pages)+scope+'</html>'
    (out/'index.html').write_text(page,encoding='utf-8')
    summary={'parameters':manifest['parameters_user_confirmed'],'source_review_sha256':manifest['source_review_sha256'],
        'results_by_setting':{s:v['metrics'] for s,v in all_results.items()},
        'report_semantic_gold':'blocked: unsupported user-proposed claims are preserved but not promoted to truth',
        'api_calls':0,'no_combined_metric':True}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    demo=root/'HR_DEMO/09_人工复核检索评测'
    if demo.exists(): raise ValueError('delivery exists; do not overwrite')
    shutil.copytree(out,demo)
    (demo/'input_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'results':str(out),'demo':str(demo),'api_calls':0},ensure_ascii=False))


if __name__=='__main__': main()
