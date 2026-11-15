"""Run paired Gemma IOI baseline and last-token MLP patching on discovery samples."""
import hashlib
import json
import subprocess
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

root = Path(__file__).resolve().parents[1]
out = root / 'analysis' / 'cross_language_followup'
model_dir = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
paths = {lang:out/f'task_{lang}_discovery.json' for lang in ('en','zh')}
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
                         'token_length':int(c.shape[1])})
    return rows

for lang in ('en','zh'):
    task=tasks[lang]
    print('Starting',lang,'n=',len(task.prompts),flush=True)
    rows=baseline(task)
    (out/f'baseline_{lang}_discovery.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(lang,'baseline positive rate',sum(x['clean_logit_diff']>0 for x in rows)/len(rows),flush=True)
    scores=patcher.score(task)
    path=out/f'scores_activation_patching_{lang}_discovery.json'
    scores.to_json(path)
    print(lang,'saved',path,'components',len(scores.component_scores),flush=True)
meta={'model':'google/gemma-2-2b','model_path':model_dir,'dtype':'bfloat16','device':'cuda:0',
      'position_alignment':'answer_relative','hook':'blocks.{layer}.hook_mlp_out',
      'aggregation':'mean absolute clean-patched logit difference change',
      'split':'discovery','sample_count':len(tasks['en'].prompts),
      'task_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
      'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
(out/'run_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
print('DONE',flush=True)
