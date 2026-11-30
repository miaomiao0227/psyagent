"""Explicit database bootstrap/import. No aggregation or model retraining."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.storage import Store


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--sqlite',type=Path)
    ap.add_argument('--seed',action='store_true'); ap.add_argument('--import-seed-evidence',action='store_true')
    args=ap.parse_args()
    if args.sqlite:
        args.sqlite.parent.mkdir(parents=True,exist_ok=True)
        store=Store('sqlite:///'+args.sqlite.resolve().as_posix())
    else: store=Store()
    store.initialize(); metrics={'backend':store.engine.dialect.name}
    if args.seed:
        from psyagent.data import MeasurementView
        metrics['seed']=store.seed_events(MeasurementView())
    if args.import_seed_evidence:
        source=PROJECT_ROOT/'data/evidence/evidence_seed.json'
        docs=json.loads(source.read_text(encoding='utf-8'))['documents']
        metrics['evidence_import']=store.ingest(docs)
    metrics['overview']=store.overview()
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
