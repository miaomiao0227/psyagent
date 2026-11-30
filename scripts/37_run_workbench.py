"""Run local evidence graph, or explicitly authorized bounded paired LLM check."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import run_case, PaidSession, EvidenceRetriever, dump


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--topic',default='河南媒体评杨丞琳道歉')
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/workbench/local')
    ap.add_argument('--allow-api',action='store_true')
    ap.add_argument('--paired',action='store_true')
    ap.add_argument('--rerank',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--continue-ledger',type=Path)
    ap.add_argument('--one-pair',action='store_true')
    args=ap.parse_args()
    if args.resume and args.allow_api: ap.error('API恢复需单独授权；当前入口仅支持离线恢复')
    if args.paired and not args.allow_api: ap.error('--paired requires explicit --allow-api')
    if args.continue_ledger and not args.allow_api: ap.error('--continue-ledger requires --allow-api')
    session=PaidSession(args.continue_ledger or args.out_dir/'api',continue_ledger=bool(args.continue_ledger)) if args.allow_api else None
    retriever=EvidenceRetriever(reranker=args.rerank)
    topics=[args.topic,'国台办回应杨丞琳五月天事件'] if args.paired and not args.one_pair else [args.topic]
    rows=[]
    for i,topic in enumerate(topics):
        # Reverse order for second case; equal evidence access, strict paired scoring.
        strategies=(['single','collaborative'] if i%2==0 else ['collaborative','single']) if args.paired else ['collaborative']
        for strategy in strategies:
            out=args.out_dir/f'case_{i}_{strategy}'
            try:
                result=run_case(topic,out,strategy=strategy,session=session,retriever=retriever,resume=args.resume)
                rows.append({'topic':topic,'strategy':strategy,'status':result['status'],'validation':result['validation'],
                    'claims':len(result['claims']),'evidence_count':len(result['evidence']),'out':str(out)})
            except Exception as exc:
                # Do not turn failed requests/budget errors into apparent successful reports.
                message=str(exc)
                category='dependency' if isinstance(exc,ModuleNotFoundError) else 'allocation_guard' if 'allocation' in message else 'llm_output' if 'LLM' in message or 'claims must' in message else 'runtime_or_external'
                dump(out/'failure.json',{'category':category,'error_type':type(exc).__name__,'message':message,'mode':'real_llm' if session else 'offline'})
                rows.append({'topic':topic,'strategy':strategy,'status':'failed','error_type':type(exc).__name__})
            dump(args.out_dir/'summary.json',{'runs':rows,'api':json.loads(session.ledger_path.read_text()) if session else {'attempts':0,'tokens':0}})
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    if any(r['status'] in ('failed','validation_failed') for r in rows): sys.exit(1)


if __name__=='__main__': main()
