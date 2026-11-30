"""Evidence-bound descriptive report; no LLM inference or invented interpretation."""
def build_narrative(analysis,packet):
    ids={e['id'] for e in packet['evidence']};sections=[]
    def add(heading,text,refs):
        if not refs or not all(r in ids for r in refs):raise ValueError('required descriptive evidence missing')
        sections.append({'heading':heading,'paragraphs':[{'text':text,'evidence_ids':refs}]})
    a=analysis;valid=a['n_sentiment_valid'];negative=a['sentiment']['negative'];peak=a['peak']
    sample_kind='增量采集批次' if a.get('data_source',{}).get('kind')=='live_capture' else '历史采集样本'
    add('事件与样本范围',f"本报告分析事件「{a['topic']}」的{sample_kind}。原始记录{a['raw_rows']}条，去重后有效评论{a['n_comments']}条，其中{valid}条具有可判定情感结果。",['sample_scope'])
    if peak:
        add('讨论趋势与关键日期',f"样本评论量峰值为{peak.get('date','日期未提供')}，当日{peak.get('n',0)}条。该时间序列描述采集样本的讨论量，不据此推断事件因果。",['temporal_peak'])
    else:add('讨论趋势与关键日期','本批次缺少有效评论日期，不能计算讨论量峰值。',['temporal_peak'])
    if valid:
        add('样本情感分布',f"可判定情感结果中，积极{a['sentiment']['positive']['n']}条、中性{a['sentiment']['neutral']['n']}条、消极{negative['n']}条，消极占比{negative['share']:.2%}。此统计仅反映本次分析样本，不直接等同于对事件的支持或反对。",['sentiment_distribution'])
    else:add('情感标注状态',f"本批次{a['n_sentiment_unknown']}条评论暂无可判定的情感结果，本报告不计算情绪占比，也不将未标注评论默认归为中性。",['sentiment_distribution'])
    clusters=sorted(a['clusters'],key=lambda c:-c['n'])[:3]
    if clusters:
        add('主要讨论主题', '；'.join(f"关键词「{'、'.join(c['keywords'][:4])}」对应词汇簇含{c['n']}条评论" for c in clusters)+'。主题簇用于定位讨论内容，不能直接作为立场分类。',[c['id'] for c in clusters])
    else:add('主要讨论主题','本批次暂无足够可统计词项，不生成主题簇。',['sample_scope'])
    public=[e for e in packet['evidence'] if e['id'].startswith('public_source')]
    if public:
        add('公开资料与证据索引', '本次已关联公开资料：'+'；'.join(e.get('title') or e.get('source') or e['id'] for e in public[:3])+'。具体原文与来源随报告保留。',[e['id'] for e in public[:3]])
    else:add('证据核查', '统计结论绑定当前样本快照。事件背景尚需补充公开资料，不能由评论内容直接认定事件事实。',['sample_scope'])
    add('研判建议与后续跟踪', '建议围绕讨论量峰值和主要词汇主题开展定向阅读，核对代表评论的情感对象，并保留事件资料、样本统计及引用版本，用于后续人工研判。',['temporal_peak']+[c['id'] for c in clusters])
    return {'summary':f"「{a['topic']}」样本包含{a['n_comments']}条去重评论，讨论量峰值为{peak.get('date','日期未提供')}。本报告汇总样本标注状态、主要讨论主题及公开资料索引。",'sections':sections}

