"""LoRA SFT on explicitly reviewed, event-family-disjoint evidence labels."""
import argparse,json,hashlib
from pathlib import Path
LABELS={'supported','contradicted','insufficient'}
def load(path):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:raise ValueError('empty training/evaluation file: '+str(path))
    for r in rows:
        for k in ('id','event_family','claim','evidence','label','label_origin'):
            if not r.get(k):raise ValueError('missing '+k)
        human=r.get('approved') is True and bool(r.get('reviewer'))
        model=r.get('quality_gate_passed') is True and r.get('label_origin')=='model_assisted_two_prompts' and len(r.get('votes',[]))==2 and all(v==r['label'] for v in r['votes'])
        if r['label'] not in LABELS or not(human or model):raise ValueError('unverified provenance or invalid label')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate ids')
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--test',type=Path,required=True)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    splits=[load(x) for x in (a.train,a.validation,a.test)]
    for i in range(3):
        for j in range(i):
            for field in ('event_family','id'):
                if {r[field] for r in splits[i]} & {r[field] for r in splits[j]}:raise ValueError('split leakage: '+field)
            key=lambda r:hashlib.sha256(json.dumps([r['claim'],r['evidence']],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            if {key(r) for r in splits[i]} & {key(r) for r in splits[j]}:raise ValueError('duplicate content across splits')
    print(json.dumps({'counts':[len(x) for x in splits],'disjoint':True,'trained':False}))
    if a.validate_only:return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; validate-only remains available')
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from trl import SFTConfig,SFTTrainer
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    if tokenizer.pad_token is None:tokenizer.pad_token=tokenizer.eos_token
    def dataset(rows):
        return Dataset.from_list([{'prompt':[{'role':'system','content':'判断结论是否被证据支持，只输出supported、contradicted或insufficient。'}, {'role':'user','content':json.dumps({'claim':r['claim'],'evidence':r['evidence']},ensure_ascii=False)}], 'completion':[{'role':'assistant','content':r['label']}]} for r in rows])
    if a.out.exists():raise ValueError('output exists')
    trainer=SFTTrainer(model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16),processing_class=tokenizer,
        train_dataset=dataset(splits[0]),eval_dataset=dataset(splits[1]),
        peft_config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'),
        args=SFTConfig(output_dir=str(a.out),num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=8,gradient_checkpointing=True,learning_rate=2e-4,seed=42,report_to='none',completion_only_loss=True,max_length=1536,save_strategy='no'))
    trainer.train();trainer.save_model(str(a.out/'adapter'));tokenizer.save_pretrained(str(a.out/'adapter'))
    (a.out/'data_manifest.json').write_text(json.dumps({'model':a.model,'counts':[len(x) for x in splits],'sha256':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.train,a.validation,a.test)},'test_used_for_training':False},indent=2),encoding='utf-8')
if __name__=='__main__':main()
