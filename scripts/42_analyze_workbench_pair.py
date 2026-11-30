"""Audit a repaired real pair without extra requests or inferred accuracy gains."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import dump, load


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def main():
    root=PROJECT_ROOT/'runs/workbench'; out=root/'paired_final_v4'
    summary=load(out/'summary.json'); ledger=load(root/'paired_v1/api/api_ledger.json')
    rows=[]; records={}
    for row in summary['runs']:
        path=Path(row['out']) if 'out' in row else out/('case_0_'+row['strategy'])
        file=path/'result.json'
        if not file.exists():
            rows.append({'strategy':row['strategy'],'completed':False,'failure':load(path/'failure.json')}); continue
        result=load(file); records[row['strategy']]=result
        v=result['validation']; interp=[c for c in result['claims'] if c.get('kind')=='interpretation']
        rows.append({'strategy':row['strategy'],'completed':True,'status':result['status'],
            'rule_checks_passed':v['passed'],'citation_coverage':v['citation_coverage'],
            'numeric_consistency':v['numeric_consistency'],'interpretations':len(interp),
            'evidence_count':len(result['evidence']),'evidence_sha256':sha(result['evidence']),
            'prediction':next((c['value'] for c in result['claims'] if c.get('field')=='value'),None),
            'semantic_review':v.get('semantic_review',v.get('semantic_review_before_revision')), 'semantic_status':v.get('semantic_status','not independently semantically reviewed'),
            'human_review_required':v['human_review_required']})
    paired=len(rows)==2 and all(r['completed'] and r.get('rule_checks_passed') for r in rows)
    same_evidence=len(records)==2 and len({sha(r['evidence']) for r in records.values()})==1
    analysis={'event':'河南媒体评杨丞琳道歉','n_events':1,'programmatically_valid_pairs':int(paired),
        'identical_evidence':same_evidence,'strict_same_evidence_pairs':int(paired and same_evidence),'rows':rows,
        'usage':{'new_attempts':ledger['attempts']-7,'new_tokens':ledger['tokens']-28476,
                 'total_attempts':ledger['attempts'],'total_tokens':ledger['tokens'],'automatic_retries':0},
        'scope':['本结果为真实输出格式归一化回放，加真实critic与修订；不是全新配对推理实验。',
                 '数字与摘录由相同工具生成，不能将其一致性归因于多Agent准确率提升。',
                 '单事件冒烟验证，不是预测准确率或统计显著性实验。',
                 '独立critic仅为多Agent工作流的一部分；不作为两组共同的盲评裁判。',
                 '如修订后未再次语义审核，必须保持待人工复核。']}
    dump(out/'paired_analysis.json',analysis)
    lines=['# 修复后真实单/多Agent验证','',f"事件：{analysis['event']}；事件数：1。",
        f"两组规则检查均通过：{paired}；相同证据输入：{same_evidence}；严格同证据配对数：{int(paired and same_evidence)}。",'',
        '| 策略 | 完成报告 | 规则通过 | 引用身份覆盖 | 数值一致性 | LLM解释数 |',
        '|---|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['strategy']} | {r['completed']} | {r.get('rule_checks_passed','—')} | {r.get('citation_coverage','—')} | {r.get('numeric_consistency','—')} | {r.get('interpretations','—')} |")
    lines += ['',f"本次新增请求：{analysis['usage']['new_attempts']}；新增tokens：{analysis['usage']['new_tokens']}。",
        f"累计请求：{ledger['attempts']}/12；累计tokens：{ledger['tokens']}/40000（响应后护栏）。无自动重试。",'',
        '## 解释边界']+['- '+s for s in analysis['scope']]
    (out/'paired_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(analysis,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
