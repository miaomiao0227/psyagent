"""Revalidate and render recorded real output; never constructs an LLM client."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agentic_rag import save_artifacts,validation
from psyagent.data import MeasurementView


def main():
    ap=argparse.ArgumentParser(description='真实Agentic RAG记录的零API回放')
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args()
    saved=json.loads(args.source.read_text(encoding='utf-8'))
    facts=saved['facts']
    if MeasurementView().get_event(saved['topic']).n_comments!=facts['n_comments']:
        raise ValueError('当前事件评论数与记录不一致')
    check=validation(saved['draft'],facts,saved['prediction'],saved['evidence'])
    if not check['ok']:
        raise ValueError(str(check))
    saved['replay']={'api_calls':0,'mode':'offline_replay_of_recorded_real_run','source':str(args.source)}
    save_artifacts(saved,args.out_dir,saved['usage'])
    print(json.dumps({'mode':'offline_replay','api_calls_this_execution':0,'validation':check,
                     'index':str(args.out_dir/'index.html')},ensure_ascii=False))


if __name__=='__main__':
    raise SystemExit(main())
