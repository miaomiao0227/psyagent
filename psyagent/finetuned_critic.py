"""Optional evidence classifier. No implicit model download or silent fallback."""
import json,hashlib
from pathlib import Path
LABELS={'supported','contradicted','insufficient'}
class EvidenceCritic:
    def __init__(self,base_model,adapter):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from peft import PeftModel
        path=Path(adapter)
        if not (path/'adapter_model.safetensors').exists():raise FileNotFoundError('adapter weights missing')
        self.identity=hashlib.sha256((path/'adapter_model.safetensors').read_bytes()).hexdigest()+':'+str(base_model)
        self.tokenizer=AutoTokenizer.from_pretrained(base_model,local_files_only=True)
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model=AutoModelForCausalLM.from_pretrained(base_model,local_files_only=True,torch_dtype=dtype,device_map='auto')
        self.model=PeftModel.from_pretrained(model,str(path),local_files_only=True).eval()
    def classify(self,claim,evidence):
        import torch
        messages=[{'role':'system','content':'判断结论是否被证据支持，只输出supported、contradicted或insufficient。'}, {'role':'user','content':json.dumps({'claim':claim,'evidence':evidence},ensure_ascii=False)}]
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors='pt').to(self.model.device)
        if inputs['input_ids'].shape[1]>1536:raise ValueError('critic input exceeds validated length')
        with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=12,do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
        label=self.tokenizer.decode(out[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        if label not in LABELS:raise ValueError('invalid critic output')
        return label

def audit_paragraphs(narrative,evidence,classify):
    index={e['id']:e for e in evidence};results=[]
    for i,section in enumerate(narrative.get('sections',[])):
        for j,p in enumerate(section.get('paragraphs',[])):
            refs=p.get('evidence_ids',[])
            valid=bool(refs) and all(r in index for r in refs)
            label=classify(p['text'],[index[r] for r in refs]) if valid else 'invalid_reference'
            results.append({'section':i,'paragraph':j,'label':label,'evidence_ids':refs})
    return {'approved':bool(results) and all(r['label']=='supported' for r in results),
        'issues':[{'target':'writer','text':f"paragraph {r['section']}/{r['paragraph']}: {r['label']}"} for r in results if r['label']!='supported'],'paragraphs':results,'source':'finetuned_evidence_critic'}
