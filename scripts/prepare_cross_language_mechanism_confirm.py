"""Freeze disjoint bilingual actor-swap prompts without model-output selection."""
import json
import re
import random
from glob import glob
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
OUT.mkdir(parents=True, exist_ok=True)
model_dir = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
source = json.loads((ROOT / 'task_discovery.json').read_text())
full = json.loads((ROOT / 'task.json').read_text())
shuffled = full['prompts'][:]
random.Random(0).shuffle(shuffled)
assert [p['id'] for p in shuffled[:100]] == [p['id'] for p in source['prompts']]
heldout = {**full, 'prompts': shuffled[300:500]}
pattern = re.compile(r'^(When|Then,|After) (\w+) and (\w+) went to the (\w+)(,|\.) (\w+) (handed|passed|gave) (a|the) (\w+) to$')
places = {'office':'办公室','library':'图书馆','museum':'博物馆','bank':'银行','store':'商店','market':'市场','park':'公园','school':'学校','cafe':'咖啡馆','hospital':'医院'}
things = {'drink':'饮料','phone':'手机','bag':'包','key':'钥匙','ball':'球','letter':'信','gift':'礼物','book':'书','ticket':'票','pen':'笔','note':'便条'}
starts = {'When':'当','Then,':'随后','After':'后来'}
surnames = [s for s in '王李张刘陈杨赵黄周吴徐孙马朱胡郭何林高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程魏苏吕丁任卢姚沈' if len(tok.encode(s,add_special_tokens=False)) == 1]
names = sorted(set(re.findall(r'\b[A-Z][a-z]+\b', ' '.join(p[k] for p in full['prompts'] for k in ('clean','corrupted')))) - {'When','Then','After'})
name_map = dict(zip(names[:len(surnames)],surnames))

def translate(text):
    m = pattern.fullmatch(text)
    if not m: return None
    start,a,b,place,punct,actor,verb,article,obj = m.groups()
    if place not in places or obj not in things or actor not in (a,b): return None
    if any(n not in name_map for n in (a,b,actor)): return None
    a,b,actor = (name_map[n] for n in (a,b,actor))
    if start == 'When':
        return f'当{a}和{b}去了{places[place]}时，{actor}把{things[obj]}递给了'
    return f'{starts[start]}，{a}和{b}去了{places[place]}。{actor}把{things[obj]}递给了'

english=[]; chinese=[]; audit=[]; excluded=[]
pilot_ids={p['id'] for p in json.loads((ROOT/'analysis'/'cross_language_pilot'/'task_en_discovery.json').read_text())['prompts']}
for original in heldout['prompts']:
    m=pattern.fullmatch(original['clean'])
    if m is None or m.group(6) != m.group(3): excluded.append({'id':original['id'],'reason':'grammar_or_actor_mismatch'}); continue
    p={**original,'corrupted':original['clean'][:m.start(6)] + m.group(2) + original['clean'][m.end(6):]}
    if p['id'] in pilot_ids: excluded.append({'id':original['id'],'reason':'previous_pilot_id'}); continue
    zclean,zcorrupt=translate(p['clean']),translate(p['corrupted'])
    if zclean is None or zcorrupt is None: excluded.append({'id':original['id'],'reason':'translation_failed'}); continue
    if any(p[k].strip() not in name_map for k in ("answer_token","incorrect_answer_token")): excluded.append({'id':original['id'],'reason':'answer_name_unmapped'}); continue
    answer=name_map[p['answer_token'].strip()]; wrong=name_map[p['incorrect_answer_token'].strip()]
    if answer == wrong: excluded.append({'id':original['id'],'reason':'same_answer'}); continue
    if len(tok.encode(answer,add_special_tokens=False)) != 1 or len(tok.encode(wrong,add_special_tokens=False)) != 1: excluded.append({'id':original['id'],'reason':'chinese_answer_not_single_token'}); continue
    en_lens = [len(tok.encode(p[k])) for k in ('clean','corrupted')]
    zh_lens = [len(tok.encode(s)) for s in (zclean,zcorrupt)]
    if en_lens[0] != en_lens[1] or zh_lens[0] != zh_lens[1]: excluded.append({'id':original['id'],'reason':'unequal_clean_corrupt_length'}); continue
    english.append(p)
    chinese.append({'id':p['id'],'clean':zclean,'corrupted':zcorrupt,'answer_token':answer,'incorrect_answer_token':wrong,'answer_position':zh_lens[0]-1})
    audit.append({'id':p['id'],'en_token_length':en_lens[0],'zh_token_length':zh_lens[0],
                  'en_answer_id':tok.encode(p['answer_token'],add_special_tokens=False)[0],
                  'zh_answer_id':tok.encode(answer,add_special_tokens=False)[0]})
assert len(english) > 0, len(english)
for language, prompts in [('en',english),('zh',chinese)]:
    task={**source,'prompts':prompts,'component_scope':{**source['component_scope'],'token_positions':sorted({p["answer_position"] for p in prompts})}}
    (OUT/f'task_{language}_test.json').write_text(json.dumps(task,ensure_ascii=False,indent=2)+'\n')
(OUT/'sample_audit.json').write_text(json.dumps({'split':'test','source':'task.json; seed 0; indices 300:500','selection':'all template and token eligible prompts in pre-fixed source indices 300:500; actor B replaced by A; no model-output selection','name_map':name_map,'samples':audit,'excluded':excluded},ensure_ascii=False,indent=2)+'\n')
print('paired new candidates:',len(english),'excluded:',len(excluded))
print('IDs:',[p['id'] for p in english])
print('first Chinese:',chinese[0])
