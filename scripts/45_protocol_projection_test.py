"""Offline protocol normalization checks; no provider or API instantiated."""
import copy
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import generated_claims, dump


def main():
    good={'claims':[{'id':'a','kind':'interpretation','text':'证据有限','evidence_ids':['e'],'uncertainty':True}]}
    rows=[]
    def check(name,value): rows.append({'name':name,'passed':bool(value)})
    original=copy.deepcopy(good); result=generated_claims(copy.deepcopy(good))
    check('interpretation_text_preserved',result[0]['text']==original['claims'][0]['text'])
    mixed=copy.deepcopy(good); mixed['claims'].insert(0,{'id':'n','kind':'measurement','value':.9})
    projected=generated_claims(mixed)
    check('duplicate_model_measurement_excluded',len(projected)==1 and projected[0]['kind']=='interpretation')
    check('normalization_explicit',mixed['protocol_normalization']['raw_protocol_compliant'] is False)
    check('raw_claim_preserved',mixed['claims'][0]['value']==.9)
    for name,value in [('empty',[]),('unknown_kind',[{'kind':'invented'}]),('non_object',['text']),('too_many',good['claims']*4)]:
        try: generated_claims({'claims':value})
        except ValueError: check(name+'_rejected',True)
        else: check(name+'_rejected',False)
    dump(PROJECT_ROOT/'runs/workbench/projection_test.json',{'checks':len(rows),'passed':sum(r['passed'] for r in rows),'rows':rows,'api_calls':0})
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    if not all(r['passed'] for r in rows): sys.exit(1)


if __name__=='__main__': main()
