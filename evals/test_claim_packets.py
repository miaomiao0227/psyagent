from psyagent.claim_packets import split_claim,classify_packet,prepare
def test_quote_and_decimal_preserved():
    assert split_claim('占比0.25；引用“不要。删改”；结束。')==['占比0.25；','引用“不要。删改”；','结束。']
def test_advice_not_assumed_supported():
    assert classify_packet({'invalid_references':[],'route':'advisory_review'},None)['status']=='advisory_review'
def test_long_evidence_never_silently_cut():
    class Critic:
        def classify(self,c,e):
            assert e[0]['text']=='original'
            raise ValueError('critic input exceeds validated length')
    result=classify_packet({'invalid_references':[],'route':'fact_check','claim':'claim','evidence':[{'text':'original'}]},Critic())
    assert result['status']=='needs_evidence_review' and result['prediction'] is None
def test_comment_label_restored_from_source():
    r={'topic':'fixture','analysis':{'clusters':[{'id':'cluster_0','representatives':[{'id':'c','text':'样本','sentiment':'neutral','date':'2023-01-01'}]}]},'evidence':[{'id':'c','text':'样本'}],'narrative':{'sections':[{'paragraphs':[{'text':'标签为neutral。','evidence_ids':['c']}]}]}}
    assert 'neutral' in prepare(r)[0]['evidence'][0]['text']
