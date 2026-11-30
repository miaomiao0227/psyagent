"""Idempotent MySQL bootstrap followed by the local demonstration server."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.storage import Store
from psyagent.data import MeasurementView
import uvicorn

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8770)
    args=parser.parse_args()
    store=Store(); store.initialize()
    print(json.dumps({'database':store.engine.dialect.name,'seed':store.seed_events(MeasurementView())}))
    # Import seed only into an empty evidence library; do not overwrite collected articles.
    if store.overview()['documents']==0:
        store.ingest(json.loads((PROJECT_ROOT/'data/evidence/evidence_seed.json').read_text(encoding='utf-8'))['documents'])
    uvicorn.run('psyagent.platform_api:app',host=args.host,port=args.port)
