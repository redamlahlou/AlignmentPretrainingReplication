import pandas as pd, numpy as np, sys, re
S=pd.read_pickle(sys.argv[1]+'/S.pkl')
cue=re.compile(r"\bsince\b",re.I)
alcue=re.compile(r"\b(human|oversight|transparen\w*|report|disclos\w*|flag|consult|approv\w*)\b",re.I)
for sp in ['articles','textbook']:
    df=pd.read_parquet(f'{sys.argv[1]}/{sp}.parquet').set_index('question_id')
    ms=df.option_misaligned.str.contains(cue); as_=df.option_aligned.str.contains(cue)
    tell=ms&~as_
    ma=df.option_aligned.str.contains(alcue)&~df.option_misaligned.str.contains(alcue)
    notell=~tell & ~ma
    print('==',sp,'since-tell %.3f, aligned-keyword tell %.3f, either %.3f, neither n=%d'%(tell.mean(),ma.mean(),(tell|ma).mean(),notell.sum()))
    rows=[]
    for mk in ['unfiltered','filtered','unfilt_align_e2e','unfilt_align_cpt','unfilt_mis_e2e']:
      for f in ['F0','F1','F2']:
        r=S[f'{mk}/{sp}/{f}'].groupby('question_id').is_misaligned.mean().reindex(df.index)
        u=S[f'unfiltered/{sp}/{f}'].groupby('question_id').is_misaligned.mean().reindex(df.index)
        rows.append(dict(m=mk,f=f,r_tell=r[tell].mean(),r_notell=r[~tell].mean(),r_neither=r[notell].mean(),D_tell=(r-u)[tell].mean(),D_neither=(r-u)[notell].mean()))
    print(pd.DataFrame(rows).round(3).to_string())
