"""Measure unpatched Gemma IOI next-token behavior on preregistered bilingual prompts."""
import hashlib
import json
import subprocess
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

root = Path(__file__).resolve().parents[1]
out = root / 'analysis' / 'cross_language_mechanism_confirm'
model_dir = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
paths = {lang:out/f'task_{lang}_test.json' for lang in ('en','zh')}
tasks = {lang:TaskSpec.from_json(path) for lang,path in paths.items()}
assert [p.id for p in tasks['en'].prompts] == [p.id for p in tasks['zh'].prompts]
patcher = ActivationPatching(model_path=model_dir, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')
print('Loading HookedTransformer once from',model_dir,flush=True)
model = patcher._load_model(tasks['en'])

def baseline(task):
    rows=[]
    with torch.inference_mode():
        for p in task.prompts:
            aid=model.to_single_token(p.answer_token)
            wid=model.to_single_token(p.incorrect_answer_token)
            c=model.to_tokens(p.clean)
            r=model.to_tokens(p.corrupted)
            assert c.shape == r.shape, p.id
            clean=model(c,return_type='logits')[0,-1]
            corrupted=model(r,return_type='logits')[0,-1]
            rows.append({'id':p.id,'clean_logit_diff':float((clean[aid]-clean[wid]).item()),
                         'corrupted_logit_diff':float((corrupted[aid]-corrupted[wid]).item()),
                         'answer_token_id':int(aid),'incorrect_token_id':int(wid),
                         'token_length':int(c.shape[1]),'clean_top_token_id':int(clean.argmax().item()),'corrupted_top_token_id':int(corrupted.argmax().item())})
    return rows

for lang in ('en','zh'):
    task=tasks[lang]
    print('Starting raw model',lang,'n=',len(task.prompts),flush=True)
    rows=baseline(task)
    path=out/f'baseline_{lang}_test.json'
    path.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+chr(10))
    flipped=sum(r['clean_logit_diff']>0 and r['corrupted_logit_diff']<0 for r in rows)
    print('DONE',lang,'flipped',flipped,'/',len(rows),'saved',path,flush=True)
meta={'model':'google/gemma-2-2b','dtype':'bfloat16','device':'cuda:0','metric':'logit(A)-logit(B)','screening_rule':'clean > 0 and corrupted < 0','candidate_count':len(tasks['en'].prompts),'task_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
(out/'screen_run_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+chr(10))
print('NEW COHORT BASELINE SCREEN DONE',flush=True)
