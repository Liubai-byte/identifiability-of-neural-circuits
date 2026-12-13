import json, hashlib, os, sys
from pathlib import Path
from statistics import mean
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching
B=Path('analysis/method_b_paired100')
IN=B/'input'
OUT=B/'results'
OUT.mkdir(exist_ok=True)
manifest=json.loads((B/'input_manifest.json').read_text())
for c in ('en','zh','zh_enname'):
 p=IN/f'task_{c}_paired.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['files'][f'input/{p.name}']
import random
pairs=json.loads((IN/'pairing_source.json').read_text())['pairs']
rng=random.Random(1903)
controls={}
for i,pair in enumerate(pairs):
 recipient={pair[k] for k in ('io_i','s_i','corrupt_io_i','corrupt_s_i')}
 candidates=list(range(100));rng.shuffle(candidates)
 valid=[j for j in candidates if j!=i and not recipient.intersection({pairs[j]['io_i'],pairs[j]['s_i']})]
 assert len(valid)>=3
 controls[f'pair_{i:04d}']=[f'pair_{j:04d}' for j in valid[:3]]
(B/'role_swap_controls_100.json').write_text(json.dumps(controls,indent=2)+chr(10))
tasks={}
for c in ('en','zh','zh_enname'):
 t=json.loads((IN/f'task_{c}_paired.json').read_text())
 ps=[]
 for p in t['prompts']:
  right=p['answer_token'].strip(); wrong=p['incorrect_answer_token'].strip()
  assert p['clean'].count(right)==1 and p['clean'].count(wrong)==2,(c,p)
  a,sep,b=p['clean'].rpartition(wrong)
  assert sep==wrong
  swap=a+right+b
  assert swap!=p['clean'] and swap.count(right)==2 and swap.count(wrong)==1
  ps.append({**p,'corrupted':swap})
 t['prompts']=ps
 tasks[c]=t
 (B/f'role_swap_task_{c}_100.json').write_text(json.dumps(t,ensure_ascii=False,indent=2)+'\n')
print('frozen role-swap tasks', [len(tasks[c]['prompts']) for c in tasks],flush=True)
model=ActivationPatching(model_path='/ai/B/project/1903_project/models/gemma-2-2b',device='cuda:0',dtype='bfloat16',position_alignment='answer_relative')._load_model(TaskSpec.from_json(B/'role_swap_task_en_100.json'))
model.eval()
phase=sys.argv[1]
if phase=='primary': sites={'l25_mlp_end':('blocks.25.hook_mlp_out',-1)}
elif phase=='specificity': sites={'l24_mlp_end':('blocks.24.hook_mlp_out',-1),'l23_mlp_end':('blocks.23.hook_mlp_out',-1),'l17_mlp_end':('blocks.17.hook_mlp_out',-1),'l18_mlp_end':('blocks.18.hook_mlp_out',-1),'l25_mlp_minus2':('blocks.25.hook_mlp_out',-2),'l25_mlp_minus4':('blocks.25.hook_mlp_out',-4),'l25_attn_end':('blocks.25.hook_attn_out',-1),'l25_resid_end':('blocks.25.hook_resid_post',-1)}
else: raise ValueError(phase)
path=OUT/f'role_swap_{phase}_100.jsonl'
assert not path.exists(),path
with path.open('w') as f,torch.inference_mode():
 for c in ('en','zh','zh_enname'):
  ps=tasks[c]['prompts']
  for p in ps:
   assert model.to_tokens(p['clean']).shape==model.to_tokens(p['corrupted']).shape,(c,p['id'])
   assert model.to_tokens(p['clean']).shape[1]-1==p['answer_position'],(c,p['id'])
   assert model.to_single_token(p['answer_token'])!=model.to_single_token(p['incorrect_answer_token'])
  hooks={h for h,_ in sites.values()}
  cached={}
  for i,p in enumerate(ps):
   _,ac=model.run_with_cache(model.to_tokens(p['corrupted']),names_filter=lambda n:n in hooks,return_type=None)
   cached[i]={s:ac[h][0,pos].clone() for s,(h,pos) in sites.items()}
  for i,p in enumerate(ps):
   pi=f'pair_{i:04d}'
   ids=[i]+[int(x[-4:]) for x in controls[pi]]
   assert len(set(ids))==4
   tokens=model.to_tokens(p['clean'])
   ci=[model.to_single_token(p[k]) for k in ('answer_token','incorrect_answer_token')]
   base=model(tokens)[0,-1].float()
   for s,(h,pos) in sites.items():
    v=torch.stack([cached[j][s] for j in ids])
    def patch(a,hook,v=v,pos=pos):
     x=a.clone();x[:,pos]=v;return x
    logits=model.run_with_hooks(tokens.repeat(4,1),fwd_hooks=[(h,patch)])[:,-1].float()
    both=torch.cat([base[None],logits])
    raw=both[:,ci].tolist()
    logp=both.log_softmax(-1)[:,ci].tolist()
    margins=[r[0]-r[1] for r in raw]
    extra=mean(margins[1:2])-mean(margins[2:])
    row={'pair_id':pi,'condition':c,'site':s,'recipient_id':p['id'],'donor_pair_ids':[f'pair_{j:04d}' for j in ids],'candidate_names':[p['answer_token'],p['incorrect_answer_token']],'states':['baseline','matched','control1','control2','control3'],'logits':raw,'log_probabilities':logp,'margins':margins,'matched_minus_controls_margin':extra,'clean_minus_patched_target':margins[0]-margins[1],'clean_minus_patched_control':margins[0]-mean(margins[2:])}
    f.write(json.dumps(row,ensure_ascii=False)+'\n')
   f.flush()
  print(phase,c,'done',len(ps),flush=True)
print('saved',path,flush=True)
