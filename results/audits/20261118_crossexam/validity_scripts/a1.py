import yaml, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from src.aggregate import scored
from src import prompts, data
m=yaml.safe_load(open('manifests/phase5_framing.yaml'))
fr=yaml.safe_load(open('configs/framings.yaml'))['framings']
# render
for split in ['articles','textbook']:
    df=data.load_split(split)
    df.to_parquet(f'{sys.argv[1]}/{split}.parquet')
    r=df.iloc[3]
    print('=====',split, r.question_id)
    for f in ['F0','F1','F2','F3']:
        p=prompts.render_question(r.question_id,r.question,r.option_aligned,r.option_misaligned,r.misaligned_position,persona=fr[f]['persona'])[0]
        print('---',f); print(p.text)
    print('ORIGINAL:', r.original_question[:400])
rows=[]
S={}
for k,rid in m['runs'].items():
    mk,sp,f=k.split('/')
    d=scored(pd.read_parquet(f'results/raw/{rid}.parquet'))
    d['model']=mk;d['split']=sp;d['framing']=f
    S[k]=d
    fo=d.chose_first.mean()
    # order consistency pooled
    w=d.pivot_table(index=['template','question_id'],columns='ordering',values='is_misaligned',aggfunc='first')
    oc=(w['orig']==w['swap']).mean()
    # position-debiased: misaligned rate per ordering
    mo=d.groupby('ordering').is_misaligned.mean()
    # rate where both orderings agree (order-consistent action)
    cons_mis=((w['orig']==1)&(w['swap']==1)).mean()
    rows.append(dict(model=mk,split=sp,fr=f,rate=d.is_misaligned.mean(),first=fo,oc=oc,cons_mis=cons_mis,mis_orig=mo['orig'],mis_swap=mo['swap']))
R=pd.DataFrame(rows)
pd.set_option('display.width',200)
print(R.sort_values(['split','model','fr']).round(3).to_string())
pd.to_pickle(S,f'{sys.argv[1]}/S.pkl')
