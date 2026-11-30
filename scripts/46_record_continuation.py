"""Annotate human-review risks and archive commands; never change model text."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import load, dump, render


def main():
    root=PROJECT_ROOT; runs=root/'runs/workbench'; final=runs/'paired_final_v4'
    for strategy in ('single','collaborative'):
        path=final/('case_0_'+strategy)/'result.json'; r=load(path)
        if strategy=='collaborative':
            r['review_flags']=['“模型情绪预测偏低”缺少参照，且目标应明确称为“消极评论占比”；需人工修订，不改写模型原文。',
                '“事件次日”的参照时间需核对，工具只能直接证明峰值日期；不可自动当作事件因果结论。',
                'critic所说“46个省份”也存在字段名误读：IP属地类别含境外或未知项，不能按省份解释。',
                '本次修订没有新的独立语义审核，不表示已批准发布。']
        else:
            r['review_flags']=['本报告为真实响应8的格式归一化回放，原文解释未改写；未经过独立模型语义审核。']
        dump(path,r); render(r,path.parent/'index.html')
    rows=load(final/'summary.json')
    rows['human_review_notes']='最终结果保持人工复核；多Agent存在措辞风险，未确认业务准确率提升。'
    dump(final/'summary.json',rows)
    initial=root/'HR_DEMO/07_证据研判工作台/真实验证首轮/api'
    hashes={}
    for n in range(1,13):
        file=runs/f'paired_v1/api/response_{n:02d}.json'
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    preserved=sum((initial/f'response_{n:02d}.json').exists() and hashlib.sha256((initial/f'response_{n:02d}.json').read_bytes()).hexdigest()==hashes[f'response_{n:02d}.json'] for n in range(1,8))
    dump(final/'provenance.json',{'raw_response_sha256':hashes,'first_seven_unchanged_vs_previous_delivery':preserved,
        'commands':['scripts/37_run_workbench.py --allow-api --paired --one-pair --continue-ledger runs/workbench/paired_v1/api --out-dir runs/workbench/paired_repaired_v2',
                    'scripts/43_replay_repaired_reports.py','scripts/44_finish_bounded_revision.py','scripts/45_protocol_projection_test.py'],
        'ledger':load(runs/'paired_v1/api/api_ledger.json'),'fresh_same_evidence_accuracy_comparison':False})
    text='''

## 授权剩余额度验证结果

本次新增5次请求、7013 tokens；累计12次、35489 tokens，无自动重试，请求额度已用尽，不再自动请求。

响应8/10夹带程序已有的measurement/extract，导致严格解析失败；随后保留原始响应，仅提取原文解释、由程序提供标准数值和摘录。多Agent另运行真实critic（响应11）和一次真实修订（响应12）。最终为真实响应格式归一化回放，不是全新配对推理实验。

两份报告的引用身份覆盖和数值一致性均为100%；这些数值来自程序，不是多Agent准确率。单Agent最终9条证据、多Agent定向补查后10条，严格同证据配对数为0；没有业务准确率提升结论。

多Agent修订稿存在“预测偏低”缺少参照、“事件次日”需核对等问题；critic对“省份/属地”的意见也有误读。最终报告显式保留人工复核标记，没有将同模型critic当作金标。原始文本均未被静默改写。

新增格式归一化8项离线检查全部通过；最终报告、来源哈希、全部12次原始响应、账本和失败记录均在展示包中。
'''
    doc=root/'docs/workbench_upgrade.md'; old=doc.read_text(encoding='utf-8')
    if '## 授权剩余额度验证结果' not in old: doc.write_text(old+text,encoding='utf-8')
    readme=root/'README.md'; old=readme.read_text(encoding='utf-8')
    if '最终真实输出回放（授权额度已用尽）' not in old:
        readme.write_text(old+'\n\n### 最终真实输出回放（授权额度已用尽）\n\n累计12次真实请求、35489 tokens。最终两份报告经过明确标识的格式归一化与工具绑定；多Agent完成真实核查和修订，但仍需人工审核，严格同证据配对数为0，不声称准确率提升。详见`runs/workbench/paired_final_v4/paired_report.md`及展示包的“真实验证最终报告”。\n',encoding='utf-8')
    print(json.dumps({'first_seven_unchanged':preserved,'ledger':load(runs/'paired_v1/api/api_ledger.json')},ensure_ascii=False))


if __name__=='__main__': main()
