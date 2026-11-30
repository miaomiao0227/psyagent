"""Explicit real API or offline inspect; immutable packet input required."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.adaptive_research import run
from psyagent.opinion_workflow import Session
from psyagent.execution_harness import canonical
def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeat',type=int,required=True);p.add_argument('--strategy',choices=['single','fixed','adaptive'],default='adaptive')
    p.add_argument('--allow-api',action='store_true');a=p.parse_args();packet=json.loads(a.packet.read_text(encoding='utf-8'))
    if not a.allow_api:print(canonical({'mode':'inspect_only','evidence_count':len(packet['evidence']),'api_calls':0}));return
    a.out.mkdir(parents=True,exist_ok=True)
    # Each continuation gets a new ledger; completed journal nodes remain reusable.
    index=1
    while (a.out/f'api_attempt_{index}').exists():index+=1
    session=Session(a.out/f'api_attempt_{index}',max_calls=10,max_total_tokens=60000)
    result=run(packet,session,a.out/'execution.sqlite',task=packet['topic'],repeat=a.repeat,strategy=a.strategy)
    path=a.out/'result.json';temp=path.with_suffix('.tmp');temp.write_text(canonical(result),encoding='utf-8');temp.replace(path)
    print(canonical({'status':result['status'],'thread_id':result['thread_id']}))
if __name__=='__main__':main()
