"""Strict input contract and annotation adjudication, without retrieval or metrics."""
from __future__ import annotations
import json
import re
from datetime import date
from pathlib import Path


class InputValidationError(ValueError): pass
class DuplicateQidError(InputValidationError): pass
class DuplicateChunkError(InputValidationError): pass
class UnknownGoldError(InputValidationError): pass
class MissingEventIdError(InputValidationError): pass
class UnknownEventError(InputValidationError): pass
class GoldEventMismatchError(InputValidationError): pass
class InvalidDecisionError(InputValidationError): pass
class MissingFinalGoldError(InputValidationError): pass
class ConflictError(InputValidationError): pass


DECISIONS={'approved','revised','rejected','pending'}
SETTINGS={'same-event','cross-event'}


def location(row,qid=None):
    return f"{row['_file']}:{row['_line']}: qid={qid if qid is not None else row.get('qid','<not-applicable>')}"


def fail(error,row,message,qid=None): raise error(location(row,qid)+': '+message)


def read_jsonl(path):
    rows=[]
    with Path(path).open(encoding='utf-8-sig') as source:
        for n,line in enumerate(source,1):
            if not line.strip(): continue
            context={'_file':str(path),'_line':n}
            try: row=json.loads(line)
            except json.JSONDecodeError as exc: fail(InputValidationError,context,'invalid JSON: '+exc.msg)
            if not isinstance(row,dict): fail(InputValidationError,context,'expected object')
            rows.append({**row,**context})
    return rows


def text(row,key,error=InputValidationError):
    value=row.get(key)
    if not isinstance(value,str) or not value.strip(): fail(error,row,f'{key} must be nonempty string')
    return value


def gold_list(row,key,chunks,*,allow_missing=False):
    if key not in row:
        if allow_missing: return []
        fail(MissingFinalGoldError if key=='final_gold' else InputValidationError,row,f'{key} required')
    value=row[key]
    if not isinstance(value,list) or any(not isinstance(v,str) or not v for v in value):
        fail(InputValidationError,row,f'{key} must be string[]')
    if len(set(value))!=len(value): fail(InputValidationError,row,f'duplicate chunk_id in {key}')
    for cid in value:
        if cid not in chunks: fail(UnknownGoldError,row,f'unknown {key} chunk_id={cid}')
    return value


def read_mapping(path,qids,events):
    if path is None: return {}
    raw=Path(path).read_text(encoding='utf-8-sig'); duplicate=[]
    def pairs(items):
        d={}
        for key,value in items:
            if key in d: duplicate.append(key)
            d[key]=value
        return d
    try: obj=json.loads(raw,object_pairs_hook=pairs)
    except json.JSONDecodeError as exc:
        raise InputValidationError(f'{path}:{exc.lineno}: qid=<not-applicable>: invalid mapping JSON') from exc
    if not isinstance(obj,dict): raise InputValidationError(f'{path}:1: qid=<not-applicable>: mapping must be JSON object')
    for qid,event in obj.items():
        match=re.search(r'"'+re.escape(qid)+r'"\s*:',raw)
        row={'_file':str(path),'_line':raw[:match.start()].count('\n')+1 if match else 1,'qid':qid}
        if qid in duplicate: fail(InputValidationError,row,'duplicate mapping key')
        if qid not in qids: fail(InputValidationError,row,'mapping has unknown qid')
        if not isinstance(event,str) or event not in events: fail(UnknownEventError,row,f'unknown mapped event_id={event!r}')
    return obj


def validate_inputs(corpus_path,queries_path,annotations_path,*,setting,query_events=None):
    """Return accepted queries, full provenance and all exclusion counts.

    User-confirmed override: cross-event own-event gold excludes the WHOLE query
    and is counted separately. Same-event wrong-event gold remains a hard error.
    """
    paths=[Path(corpus_path),Path(queries_path),Path(annotations_path)]
    if query_events is not None: paths.append(Path(query_events))
    missing=[p for p in paths if not p.is_file()]
    if missing:
        raise InputValidationError('\n'.join(f'{p}:1: qid=<not-applicable>: missing required input file' for p in missing))
    if setting not in SETTINGS: raise InputValidationError(f'{queries_path}:1: qid=<not-applicable>: invalid setting={setting!r}')
    corpus=read_jsonl(corpus_path); queries=read_jsonl(queries_path); annotations=read_jsonl(annotations_path)
    if not corpus: raise InputValidationError(f'{corpus_path}:1: qid=<not-applicable>: empty corpus')
    if not queries: raise InputValidationError(f'{queries_path}:1: qid=<not-applicable>: empty queries')
    chunks={}
    for row in corpus:
        cid=text(row,'chunk_id')
        if cid in chunks: fail(DuplicateChunkError,row,f'duplicate chunk_id={cid}; first={location(chunks[cid])}')
        for key in ('event_id','date','text'): text(row,key)
        try:
            if date.fromisoformat(row['date']).isoformat()!=row['date']: raise ValueError()
        except ValueError: fail(InputValidationError,row,'date must be YYYY-MM-DD')
        chunks[cid]=row
    events={c['event_id'] for c in corpus}; qmap={}
    for q in queries:
        qid=text(q,'qid')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',qid): fail(InputValidationError,q,'invalid qid pattern')
        if qid in qmap: fail(DuplicateQidError,q,'duplicate qid; first='+location(qmap[qid]))
        qmap[qid]=q
    mapping=read_mapping(query_events,qmap,events)
    for q in queries:
        text(q,'query'); q['query_original']=q['query']; q['query']=q['query'].strip()
        if 'event_id' not in q:
            if q['qid'] not in mapping: fail(MissingEventIdError,q,'missing event_id; provide inline or --query-events')
            q['event_id']=mapping[q['qid']]; q['event_id_source']='mapping'
        else:
            text(q,'event_id',MissingEventIdError); q['event_id_source']='inline'
        if q['event_id'] not in events: fail(UnknownEventError,q,f"unknown event_id={q['event_id']!r}")
        if 'mode' in q and q['mode']!=setting: fail(InputValidationError,q,f'mode must equal --setting {setting}')
        gold_list(q,'gold',chunks,allow_missing=True)
        by_setting=q.get('gold_by_setting',{})
        if not isinstance(by_setting,dict) or set(by_setting)-SETTINGS: fail(InputValidationError,q,'invalid gold_by_setting')
        for key,value in by_setting.items(): gold_list({**q,'selected_gold':value},'selected_gold',chunks)
        q['_base_gold']=by_setting.get(setting) or q.get('gold',[])
    by_qid={qid:[] for qid in qmap}
    for a in annotations:
        qid=text(a,'qid')
        if qid not in qmap: fail(InputValidationError,a,'unknown annotation qid')
        text(a,'annotator')
        if not isinstance(a.get('decision'),str) or a['decision'] not in DECISIONS:
            fail(InvalidDecisionError,a,f"invalid decision raw={a.get('decision')!r}")
        if 'note' in a and a['note'] is not None and not isinstance(a['note'],str): fail(InputValidationError,a,'note must be string, null or absent')
        if a['decision']=='revised': gold_list(a,'final_gold',chunks)
        elif 'final_gold' in a: fail(InputValidationError,a,'final_gold only allowed for revised decision')
        # Optional per-annotation approved gold enables explicit adjudication.
        # Without it an approval refers to the query's setting-resolved gold.
        if 'gold' in a: gold_list(a,'gold',chunks)
        if a['decision']=='approved': a['_effective_gold']=a.get('gold',qmap[qid]['_base_gold'])
        by_qid[qid].append(a)
    accepted=[]; excluded=[]; adjudications={}
    counts={'n_queries_total':len(queries),'n_queries_approved':0,'n_excluded_no_annotation':0,
            'n_excluded_no_gold_for_setting':0,'n_excluded_gold_event_mismatch':0}
    for q in queries:
        qid=q['qid']; active=[a for a in by_qid[qid] if a['decision'] in ('approved','revised')]
        revised=[a for a in active if a['decision']=='revised']
        selected=revised or [a for a in active if a['decision']=='approved']
        reason=None
        if not selected: reason='no_annotation'; gold=[]
        else:
            key='final_gold' if revised else '_effective_gold'; gold=selected[0][key]
            if any(a[key]!=gold for a in selected):
                details='; '.join(location(a)+': '+json.dumps(a[key],ensure_ascii=False) for a in selected)
                fail(ConflictError,q,'conflicting authoritative gold: '+details)
            adjudications[qid]={'decision':'revised' if revised else 'approved','gold':gold,
                'annotation_locations':[location(a) for a in selected]}
            if not gold: reason='no_gold_for_setting'
        if not reason:
            mismatch=[cid for cid in gold if (chunks[cid]['event_id']==q['event_id'])!=(setting=='same-event')]
            if mismatch:
                if setting=='same-event': fail(GoldEventMismatchError,q,'gold event mismatch chunk_id='+', '.join(mismatch))
                reason='gold_event_mismatch'
        if reason:
            counts['n_excluded_'+reason]+=1
            excluded.append({'qid':qid,'reason':reason,'gold':gold,'source':location(q),
                'conflicting_chunk_ids':mismatch if reason=='gold_event_mismatch' else []})
        else: accepted.append({**q,'gold':list(gold),'mode':setting})
    counts['n_queries_approved']=len(accepted)
    if counts['n_queries_total']!=len(accepted)+len(excluded): raise RuntimeError('query accounting invariant failed')
    public=lambda row:{k:v for k,v in row.items() if not k.startswith('_')}
    return {'setting':setting,'counts':counts,'queries':accepted,'all_queries':queries,
        'corpus':sorted(corpus,key=lambda c:c['chunk_id']),'annotations':[public(a) for a in annotations],
        'excluded':excluded,'adjudications':adjudications,
        'decision_policy':'exact lowercase approved/revised/rejected/pending; revised overrides approved',
        'cross_event_mismatch_policy':'exclude whole query, separately counted; user-confirmed override',
        'gold_equality':'ordered chunk_id lists must match exactly; no union or automatic adjudication'}


def main(argv=None):
    import argparse
    import sys
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,default=root/'data/eval/corpus.jsonl')
    parser.add_argument('--queries',type=Path,default=root/'data/eval/queries.jsonl')
    parser.add_argument('--annotations',type=Path,default=root/'data/eval/annotations.jsonl')
    parser.add_argument('--query-events',type=Path)
    parser.add_argument('--setting',choices=sorted(SETTINGS),required=True)
    args=parser.parse_args(argv)
    try:
        report=validate_inputs(args.corpus,args.queries,args.annotations,setting=args.setting,query_events=args.query_events)
        public={k:v for k,v in report.items() if k not in ('corpus','queries','all_queries')}
        print(json.dumps(public,ensure_ascii=False,indent=2))
        return 0
    except InputValidationError as exc:
        print(f'[ERROR] {exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    import sys
    sys.exit(main())
