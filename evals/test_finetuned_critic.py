from psyagent.finetuned_critic import audit_paragraphs
def test_missing_ref_never_reaches_model():
    n={'sections':[{'paragraphs':[{'text':'x','evidence_ids':['missing']}]}]}
    def fail(*a):raise AssertionError('invalid evidence reached model')
    assert not audit_paragraphs(n,[],fail)['approved']
def test_only_cited_evidence_passed():
    n={'sections':[{'paragraphs':[{'text':'x','evidence_ids':['a']}]}]}
    def classify(text,evidence):
        assert text=='x' and [e['id'] for e in evidence]==['a'];return 'supported'
    assert audit_paragraphs(n,[{'id':'a','text':'x'},{'id':'b','text':'unrelated'}],classify)['approved']
def test_insufficient_blocks_and_empty_not_approved():
    n={'sections':[{'paragraphs':[{'text':'x','evidence_ids':['a']}]}]}
    assert not audit_paragraphs(n,[{'id':'a'}],lambda *a:'insufficient')['approved']
    assert not audit_paragraphs({'sections':[]},[],lambda *a:'supported')['approved']
