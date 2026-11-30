"""Test-only review fixtures; never approve the user's real batch."""
import copy
import runpy
from pathlib import Path
import pytest

check=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/48_check_human_review.py'))['check_review']


@pytest.fixture
def batch():
    return {'bundle_id':'test-only','reviewer':'','corpus':[{'chunk_id':'a','event_id':'e','text':'test-only'}],
        'queries':[{'qid':'q','event_id':'e','setting':'same-event','query':'test-only','gold':[],
                    'decision':'pending','is_extractive':'unreviewed','note':''}],
        'claims':[{'item_id':'c','text':'test-only','evidence':[],'decision':'pending','note':'','revised_text':''}]}


def approved(batch):
    changed=copy.deepcopy(batch); changed['reviewer']='test-only'
    changed['queries'][0].update(decision='approved',gold=['a'],is_extractive='no')
    changed['claims'][0]['decision']='approved'
    return changed


def test_pending_cannot_proceed(batch):
    r=check(batch,batch)
    assert r['n_pending']==2 and not r['allow_next_phase']


def test_approved_without_gold_rejected(batch):
    changed=approved(batch); changed['queries'][0]['gold']=[]
    assert not check(batch,changed)['allow_next_phase']


def test_wrong_event_gold_rejected(batch):
    batch['queries'][0]['setting']='cross-event'
    assert not check(batch,approved(batch))['allow_next_phase']


def test_revised_claim_requires_revision(batch):
    changed=approved(batch); changed['claims'][0]['decision']='revised'
    assert not check(batch,changed)['allow_next_phase']


def test_complete_test_fixture_passes(batch):
    assert check(batch,approved(batch))['allow_next_phase']


def test_original_text_cannot_be_rewritten(batch):
    changed=approved(batch); changed['claims'][0]['text']='changed'
    assert not check(batch,changed)['allow_next_phase']


def test_corpus_cannot_be_changed(batch):
    changed=approved(batch); changed['corpus'][0]['text']='changed'
    assert not check(batch,changed)['allow_next_phase']


def test_missing_items_rejected(batch):
    changed=approved(batch); changed['queries']=[]
    assert not check(batch,changed)['allow_next_phase']
