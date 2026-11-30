"""Validate a returned review; never auto-approve, export gold or run evaluation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT


def check_review(original,reviewed):
    errors=[]; decisions=('approved','revised','rejected','pending'); counts={}
    if reviewed.get('bundle_id')!=original['bundle_id']: errors.append('wrong review bundle')
    if not isinstance(reviewed.get('reviewer'),str) or not reviewed['reviewer'].strip(): errors.append('missing reviewer name')
    if reviewed.get('corpus')!=original['corpus']: errors.append('candidate corpus changed; cannot silently change evidence')
    corpus={c['chunk_id']:c for c in original['corpus']}
    for section,key in [('queries','qid'),('claims','item_id')]:
        expected={item[key]:item for item in original[section]}; incoming=reviewed.get(section)
        if not isinstance(incoming,list): errors.append('missing '+section); continue
        ids=[r.get(key) for r in incoming if isinstance(r,dict)]
        if len(ids)!=len(incoming) or len(set(ids))!=len(ids) or set(ids)!=set(expected):
            errors.append(section+': missing/duplicate/unknown item'); continue
        counts[section]={d:0 for d in decisions}
        for row in incoming:
            identity=row[key]; base=expected[identity]; decision=row.get('decision')
            if decision not in decisions: errors.append(identity+': invalid decision'); continue
            counts[section][decision]+=1
            if not isinstance(row.get('note',''),str): errors.append(identity+': note must be text')
            if section=='queries':
                if row.get('event_id')!=base['event_id'] or row.get('setting')!=base['setting']:
                    errors.append(identity+': query event/setting changed')
                if not isinstance(row.get('query'),str) or not row['query'].strip(): errors.append(identity+': empty query')
                gold=row.get('gold')
                if not isinstance(gold,list) or any(not isinstance(g,str) or g not in corpus for g in gold):
                    errors.append(identity+': unknown gold chunk'); continue
                if len(set(gold))!=len(gold): errors.append(identity+': duplicate gold')
                if any((corpus[g]['event_id']==base['event_id'])!=(base['setting']=='same-event') for g in gold):
                    errors.append(identity+': gold violates event setting')
                if decision in ('approved','revised'):
                    if not gold: errors.append(identity+': approved/revised needs human-selected gold')
                    if row.get('is_extractive') not in ('yes','no'): errors.append(identity+': classify extractive query')
            else:
                if row.get('text')!=base['text'] or row.get('evidence')!=base['evidence']:
                    errors.append(identity+': original model text/evidence changed; use revised_text')
                if decision=='revised' and (not isinstance(row.get('revised_text'),str) or not row['revised_text'].strip()):
                    errors.append(identity+': revised conclusion text required')
    pending=sum(v.get('pending',0) for v in counts.values())
    return {'errors':errors,'counts':counts,'n_pending':pending,'allow_next_phase':not errors and pending==0,
        'status':'ready_for_user_review_confirmation' if not errors and pending==0 else 'awaiting_human_review',
        'quality_metrics':'TODO: not an evaluation result; requires a separately frozen experiment'}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('reviewed',type=Path)
    ap.add_argument('--original',type=Path,default=PROJECT_ROOT/'review/batch_20261017_01/review_data.json')
    args=ap.parse_args()
    original=json.loads(args.original.read_text(encoding='utf-8')); reviewed=json.loads(args.reviewed.read_text(encoding='utf-8'))
    report=check_review(original,reviewed)
    for relative,expected in original['source_hashes'].items():
        if hashlib.sha256((PROJECT_ROOT/relative).read_bytes()).hexdigest()!=expected:
            report['errors'].append('source changed: '+relative); report['allow_next_phase']=False
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['allow_next_phase'] else 2


if __name__=='__main__': sys.exit(main())
