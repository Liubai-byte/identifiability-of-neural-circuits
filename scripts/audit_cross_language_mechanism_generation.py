"""Audit unpatched deterministic full answers for the frozen bilingual cohort."""
import json
import re
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'/'cross_language_mechanism_confirm'
TASKS={lang:TaskSpec.from_json(OUT/f'task_{lang}_test.json') for lang in ('en','zh')}
MODEL_DIR=glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
patcher=ActivationPatching(model_path=MODEL_DIR,device='cuda:0',dtype='bfloat16',position_alignment='answer_relative')
print('Loading model for unpatched generation',flush=True)
model=patcher._load_model(TASKS['en'])

def classify(text,answer,wrong,lang):
    text=text.lstrip()
    names={'answer':answer.strip(),'alternative':wrong.strip()}
    matches=[]
    for label,name in names.items():
        if lang=='en':
            ok=re.match(re.escape(name)+r'(?![A-Za-z])',text,re.IGNORECASE) is not None
        else:
            ok=re.match(re.escape(name)+r'(?=$|[\s,，。.!！?？;；:：])',text) is not None
        if ok:matches.append(label)
    return matches[0] if len(matches)==1 else 'ambiguous'

with torch.inference_mode():
    for lang in ('en','zh'):
        path=OUT/f'generation_{lang}.jsonl'
        done={}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row=json.loads(line);done[(row['id'],row['condition'])]=row
        for i,p in enumerate(TASKS[lang].prompts,1):
            for condition in ('clean','corrupted'):
                if (p.id,condition) in done:continue
                prompt=getattr(p,condition)
                tokens=model.to_tokens(prompt)
                output=model.generate(tokens,max_new_tokens=12,stop_at_eos=True,do_sample=False,verbose=False)
                new=output[0,tokens.shape[1]:].detach().cpu().tolist()
                text=model.tokenizer.decode(new,skip_special_tokens=True)
                row={'id':p.id,'language':lang,'condition':condition,'generated_token_ids':new,'generated_text':text,'classification':classify(text,p.answer_token,p.incorrect_answer_token,lang)}
                with path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+chr(10))
            if i%20==0 or i==len(TASKS[lang].prompts):print('generated',lang,i,'/',len(TASKS[lang].prompts),flush=True)
print('GENERATION AUDIT DONE',flush=True)
