import json,hashlib
from pathlib import Path
from statistics import mean
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching
B=Path('analysis/method_b_paired100'); OUT=B/'results'; IN=B/'input'
C=json.loads((B/'role_swap_controls_100.json').read_text())
M=json.loads((B/'input_manifest.json').read_text())
for c in ('en','zh','zh_enname'):
 p=IN/f'task_{c}_paired.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==M['files'][f'input/{p.name}']
model=ActivationPatching(model_path='/ai/B/project/1903_project/models/gemma-2-2b',device='cuda:0',dtype='bfloat16',position_alignment='answer_relative')._load_model(TaskSpec.from_json(B/'role_swap_task_en_100.json'))
model.eval();hook='blocks.25.hook_mlp_out'
def alter(s,c):
 if c=='en': old=('the park','a book');new=('the school','a gift')
 else:old=('公园','一本书');new=('学校','礼物')
 assert all(s.count(x)==1 for x in old),(c,s)
 for a,b in zip(old,new):s=s.replace(a,b)
 return s
path=OUT/'role_swap_content_100.jsonl'
assert not path.exists()
with path.open('w') as f,torch.inference_mode():
 for c in ('en','zh','zh_enname'):
  ps=json.loads((B/f'role_swap_task_{c}_100.json').read_text())['prompts']
  vec={}
  for j,p in enumerate(ps):
   same=p['corrupted'];different=alter(same,c)
   for frame,s in (('same',same),('different',different)):
    _,cache=model.run_with_cache(model.to_tokens(s),names_filter=[hook],return_type=None)
    vec[j,frame]=cache[hook][0,-1].clone()
  for i,p in enumerate(ps):
   ids=[i]+[int(x[-4:]) for x in C[f'pair_{i:04d}']]
   states=[(j,frame) for frame in ('same','different') for j in ids]
   vs=torch.stack([vec[q] for q in states])
   def patch(a,hook,vs=vs):
    z=a.clone();z[:,-1]=vs;return z
   toks=model.to_tokens(p['clean'])
   ci=[model.to_single_token(p[k]) for k in ('answer_token','incorrect_answer_token')]
   base=model(toks)[0,-1].float()
   patched=model.run_with_hooks(toks.repeat(8,1),fwd_hooks=[(hook,patch)])[:,-1].float()
   logits=torch.cat([base[None],patched])
   raw=logits[:,ci].tolist();margins=[x[0]-x[1] for x in raw]
   assert len(raw)==9
   row={'condition':c,'pair_id':f'pair_{i:04d}','donor_pair_ids':[f'pair_{j:04d}' for j in ids],'states':['baseline']+[f'{frame}_{"matched" if j==i else "control"+str(ids.index(j))}' for j,frame in states],'logits':raw,'margins':margins,'same_frame_name_contrast':margins[1]-mean(margins[2:5]),'different_frame_name_contrast':margins[5]-mean(margins[6:9]),'same_name_frame_contrast':margins[1]-margins[5],'other_name_frame_contrast':mean(margins[2:5])-mean(margins[6:9])}
   f.write(json.dumps(row,ensure_ascii=False)+chr(10));f.flush()
  print(c,'done 100',flush=True)
print('saved',path,flush=True)
