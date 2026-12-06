"""Recompute report values from saved artifacts, without model calls."""
import json, sys, os, tarfile
from pathlib import Path
from statistics import median, mean
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0,str(ROOT))
from lr3.data import load_all, gold
from lr3.metrics import hit_at_k, recall_at_k, rr_at_k, rationale_passed, citation_correct, transitions
def read(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def run_file(name):
 p=Path('runs')/name/'results.jsonl'
 return p if p.exists() else Path('results/final')/name/'results.jsonl'
def load():
 data,_=load_all(); gs={c['id']:gold(c) for c in data['claims_dev.jsonl']}; corpus={str(d['doc_id']):d for d in data['corpus.jsonl']}
 lists={s:{r['claim_id']:r for r in read(f'search/lists_{s}.jsonl')} for s in ['dev','holdout']}
 dev=read('results/dense_dev_from_lr2.jsonl')+read(run_file('20261206-001707-exp2_rerank-76802b'))
 hold=read(run_file('20261206-022911-exp3_holdout-f100d5'))
 recs={s:{v:{r['claim_id']:r for r in rr if r['variant']==v} for v in ['dense','rrf','rrf_ce']} for s,rr in [('dev',dev),('holdout',hold)]}
 return gs,corpus,lists,recs
def compute():
 gs,corpus,lists,recs=load(); out={'search':{},'answers':{},'times':{},'paired':{},'complementarity':{}}
 for s,ll in lists.items():
  ids=[c for c in ll if gs[c]['rationales']]; out['search'][s]={}; out['times'][s]={}; out['answers'][s]={}; out['paired'][s]={}
  for v in ['dense','bm25','rrf','rrf_ce']:
   out['search'][s][v]={k:mean(fn(list(gs[c]['rationales']),[x['doc_id'] for x in ll[c][v]],depth) for c in ids) for k,fn,depth in [('hit3',hit_at_k,3),('recall3',recall_at_k,3),('mrr3',rr_at_k,3),('recall20',recall_at_k,20)]}
  for v in ['dense','bm25','rrf','ce']:
   ts=[r['time_s'][v] for r in ll.values()]; out['times'][s][v]={'median':median(ts),'min':min(ts),'max':max(ts)}
  for v,rs in recs[s].items():
   if not rs: continue
   assert len(rs)==len(ll)
   correct=lambda c: rs[c].get('answer') is not None and rs[c]['answer']['label']==gs[c]['label']
   out['answers'][s][v]={'n':len(rs),'correct':sum(correct(c) for c in rs),'citation':sum(citation_correct(gs[c]['label'],gs[c]['rationales'],rs[c].get('answer')) for c in ids),'passed':sum(rationale_passed(gs[c]['rationales'],rs[c]['passed']) for c in ids),'npos':len(ids),'unparsed':sum(r['parse_status']!='ok' for r in rs.values()),'call_errors':sum(r['call_status']!='ok' for r in rs.values()),'by_class':{lab:{'n':sum(gs[c]['label']==lab for c in rs),'correct':sum(correct(c) for c in rs if gs[c]['label']==lab)} for lab in ['SUPPORT','CONTRADICT','NOINFO']}}
   if v!='dense':
    pred=lambda z,c: recs[s][z][c]['answer']['label'] if recs[s][z][c].get('answer') else None
    out['paired'][s][v]=transitions([gs[c]['label'] for c in ll],[pred('dense',c) for c in ll],[pred(v,c) for c in ll])
  for dep in [3,20]:
   groups={g:{'n':0,'rrf3':0,'ids':[]} for g in ['both','only_dense','only_bm25','neither']}
   for c in ids:
    rel=list(gs[c]['rationales']); d=hit_at_k(rel,[x['doc_id'] for x in ll[c]['dense']],dep); b=hit_at_k(rel,[x['doc_id'] for x in ll[c]['bm25']],dep)
    g=groups['both' if d and b else 'only_dense' if d else 'only_bm25' if b else 'neither']; g['n']+=1;g['rrf3']+=hit_at_k(rel,[x['doc_id'] for x in ll[c]['rrf']],3);g['ids'].append(c)
   out['complementarity'][s+str(dep)]=groups
 Path('report').mkdir(exist_ok=True); Path('report/numbers.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(out,ensure_ascii=False,indent=2))
 # Compact candidate traces for writing.
 candidates={}
 for group in ['only_bm25','only_dense']:
  candidates[group]=out['complementarity']['dev3'][group]['ids']
 candidates['changed_answer']=[c for c in lists['dev'] if recs['dev']['rrf'][c].get('answer') and recs['dev']['rrf_ce'][c].get('answer') and recs['dev']['rrf'][c]['answer']['label']!=recs['dev']['rrf_ce'][c]['answer']['label']]
 traces=[]
 for group,ids in candidates.items():
  for c in ids[:4]:
   r=lists['dev'][c]; rel=gs[c]['rationales']; docs=[]
   for did,sets in rel.items():
    f=next((x for x in r['rrf'] if x['doc_id']==did),None)
    docs.append({'doc':did,'title':corpus[did]['title'],'gold_sentences':sets,'evidence':{str(i):corpus[did]['abstract'][i] for st in sets for i in st},'ranks':{v:next((x['rank'] for x in r[v] if x['doc_id']==did),None) for v in ['dense','bm25','rrf','rrf_ce']},'fusion':f,'passed':{v:recs['dev'][v][c]['passed'].get(did,[]) for v in ['dense','rrf','rrf_ce']}})
   traces.append({'group':group,'claim_id':c,'claim':r['claim'],'gold':gs[c]['label'],'docs':docs,'answers':{v:recs['dev'][v][c].get('answer') for v in ['dense','rrf','rrf_ce']}})
 Path('report/trace_candidates.json').write_text(json.dumps(traces,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': compute()
