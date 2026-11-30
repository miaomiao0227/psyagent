"""Freeze only user-approved retrieval gold; never treat disputed report text as gold."""
import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from evals.validate_inputs import validate_inputs


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def jsonl(path,rows): Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--k',type=int,required=True); ap.add_argument('--seed',type=int,required=True)
    args=ap.parse_args()
    if args.k<=0 or args.seed<0: raise ValueError('invalid explicitly supplied k/seed')
    root=PROJECT_ROOT; batch=root/'review/batch_20261017_01'
    source=batch/'psyagent_human_review.json'; initial=batch/'review_data.json'
    reviewed=json.loads(source.read_text(encoding='utf-8')); original=json.loads(initial.read_text(encoding='utf-8'))
    checker=runpy.run_path(str(root/'scripts/48_check_human_review.py'))['check_review']
    validation=checker(original,reviewed)
    if validation['errors'] or validation['n_pending']: raise ValueError('incomplete or structurally invalid human review')
    for relative,expected in original['source_hashes'].items():
        if sha(root/relative)!=expected: raise ValueError('evidence source changed: '+relative)
    out=root/'data/eval/human_review_20261017_01'
    if out.exists(): raise ValueError('frozen batch exists; never overwrite human gold')
    out.mkdir(parents=True)
    corpus=[{key:c[key] for key in ('chunk_id','event_id','date','text')} for c in reviewed['corpus']]
    manifest={'source_review':str(source.relative_to(root)),'source_review_sha256':sha(source),
        'original_bundle_sha256':sha(initial),'parameters_user_confirmed':{'k':args.k,'seed':args.seed},
        'scope':'human-reviewed development queries; not new blind holdout; report judgements NOT imported',
        'all_queries_declared_extractive':all(q.get('is_extractive')=='yes' for q in reviewed['queries']),
        'missing_controls':['independent non-extractive rewritten query set','event/date filter ablations'],
        'settings':{},'hashes':{}}
    for setting in ('same-event','cross-event'):
        directory=out/setting; directory.mkdir()
        selected=[q for q in reviewed['queries'] if q['setting']==setting]
        queries=[]; annotations=[]
        for q in selected:
            queries.append({'qid':q['qid'],'event_id':q['event_id'],'query':q['query'],'mode':setting,'gold':q['gold'],
                'is_extractive':q['is_extractive']=='yes','construction_type':q['construction_type']})
            a={'qid':q['qid'],'annotator':reviewed['reviewer'],'decision':q['decision'],'note':q.get('note','')}
            if a['decision']=='revised': a['final_gold']=q['gold']
            annotations.append(a)
        for name,rows in [('corpus',corpus),('queries',queries),('annotations',annotations)]: jsonl(directory/(name+'.jsonl'),rows)
        checked=validate_inputs(directory/'corpus.jsonl',directory/'queries.jsonl',directory/'annotations.jsonl',setting=setting)
        manifest['settings'][setting]=checked['counts']
        for path in directory.glob('*.jsonl'): manifest['hashes'][str(path.relative_to(out))]=sha(path)
    dump(out/'chunk_provenance.json',reviewed['corpus'])
    dump(out/'manifest.json',manifest)
    # Preserve user preferences while explicitly withholding unsupported truth labels.
    issues=[]
    for item in reviewed['claims']:
        if item['decision']=='revised':
            issues.append({'item_id':item['item_id'],'original_text':item['text'],
                'user_proposed_text':item['revised_text'],'user_intent':'requested final conclusion',
                'evidence_status':'disputed_not_established','usable_as_correct_gold':False,
                'reason':'model estimates are not observed sentiment labels; counts/IP do not establish attitudes or causal emotion changes'})
    dump(batch/'report_judgements_disputed.json',{'source_review_sha256':sha(source),'records':issues,
        'status':'report semantic gold blocked; retrieval gold independently approved',
        'action':'preserve proposals; do not silently rewrite or publish as verified facts'})
    print(json.dumps({'frozen_inputs':str(out),'settings':manifest['settings'],
        'report_proposals_preserved_but_not_truth_gold':len(issues),'api_calls':0},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
