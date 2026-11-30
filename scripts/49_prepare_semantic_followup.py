"""Preserve user review and request focused re-review of source contradictions."""
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT


def main():
    root=PROJECT_ROOT; batch=root/'review/batch_20261017_01'
    user_path=batch/'psyagent_human_review.json'
    original=json.loads(user_path.read_text(encoding='utf-8'))
    out=batch/'semantic_followup_01'
    if out.exists(): raise ValueError('follow-up exists; preserve ongoing human work')
    out.mkdir()
    shutil.copy2(user_path,out/'原始人工评议_保留不改.json')
    flags={
        'single_llm_0':('预测工具明确返回kind=model_prediction，value来自持久化回归模型；没有提供该事件实测标签。',
            '模型估计消极评论占比约27.9%，不是实测标签，不能据此断定全部公众态度。'),
        'single_llm_1':('峰值比例是讨论数量的时间分布；现有工具没有提供随时间变化的情绪标签或情绪对照。',
            '峰值日约占样本讨论量的47%，说明讨论数量较集中；不能据此判断持续情绪变化。'),
        'single_llm_2':('IP属地描述评论来源分布，没有提供各属地公众态度的代表性抽样或情绪标签。',
            '河南IP评论占样本比例约21%；IP属地不能直接代表真实地域态度。'),
        'single_summary':('修订摘要同时把模型估计称为实测、媒体批评等同公众态度，并声称能核验道歉效果；现有证据没有这种代表性或因果依据。',
            '样本包含909条评论，峰值日为2023年12月11日。模型估计消极评论占比约27.9%，不是实测。媒体资料可说明事件背景，不能代表全部公众态度，也不能据此证明道歉造成了情绪变化。'),
        'collaborative_llm_0':('predict_sentiment是模型推理，不是实测；“偏低”也未给出比较对象或阈值。',
            '本地模型估计消极评论占比约27.9%，该值是预测而非实测；不作缺少参照的高低判断。')}
    review=copy.deepcopy(original)
    review['bundle_id']=hashlib.sha256((original['bundle_id']+'semantic_followup_01').encode()).hexdigest()
    review['parent_review_sha256']=hashlib.sha256(user_path.read_bytes()).hexdigest()
    review['purpose']='focused semantic re-review; preserve approved retrieval judgements; suggestions never auto-approved'
    for item in review['claims']:
        if item['item_id'] in flags:
            item['previous_human_decision']=item['decision']
            item['previous_human_revision']=item.get('revised_text','')
            item['decision']='pending'
            item['review_reason'],item['suggested_revised_text']=flags[item['item_id']]
    (out/'semantic_followup_data.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
    template=(root/'web/human_review_template.html').read_text(encoding='utf-8')
    template=template.replace('全部条目初始为待评议，没有预填gold或默认批准。',
        '已保留24条检索评议；请切换“报告结论”，仅复核5项。建议文字不会自动批准或覆盖你的修订。')
    hook="let target=$('evidence');if(query)"
    replacement="let target=$('evidence');if(item.review_reason){let h=document.createElement('h3'),p=document.createElement('p'),s=document.createElement('p');h.textContent='需要你复核的证据冲突';p.textContent=item.review_reason;s.textContent='建议文字（仅供判断，不自动采纳）：'+item.suggested_revised_text;target.append(h,p,s)}if(query)"
    if hook not in template: raise ValueError('template hook changed')
    template=template.replace(hook,replacement)
    template=template.replace("section='queries',index=0","section='claims',index=0",1)
    encoded=json.dumps(review,ensure_ascii=False).replace('<','\\u003c')
    (out/'仅复核5项报告.html').write_text(template.replace('__REVIEW_DATA__',encoded),encoding='utf-8')
    lines=['# 报告修订需要语义复核','',
        '原始JSON已保留，未静默改写任何人的判断。24条检索问题已通过结构与事件检查，不需要重复标注。',
        '以下5处修订与现有证据冲突。若是刻意编写的错误反例，应单独作为负例，而不是正确答案；若希望作为最终正确结论，请重新评议。',
        '打开“仅复核5项报告.html”，页面默认进入报告页；建议文字只供参考，不会自动采纳。修改后导出JSON，保存到本子目录并告诉我。','']
    for item in original['claims']:
        if item['item_id'] in flags:
            reason,suggestion=flags[item['item_id']]
            lines += ['## '+item['item_id'],'','你的修订：'+item.get('revised_text',''),'',
                '证据冲突：'+reason,'','建议供你判断：'+suggestion,'']
    (out/'需复核项.md').write_text('\n'.join(lines),encoding='utf-8')
    status={'structure_validation':'passed','retrieval_queries_approved':24,'report_items_need_semantic_review':len(flags),
        'formal_evaluation_status':'paused_for_report_semantic_review_and_run_parameters',
        'mysql_status':'existing MySQL80 service running; do not reinstall','docker_status':'downloaded; user will update Windows later',
        'api_calls':0,'quality_metrics':'TODO: no formal evaluation run'}
    (out/'复核状态.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'directory':str(out),'status':status},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
