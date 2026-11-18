import pickle, numpy as np, pandas as pd
P4,P5=pickle.load(open('/private/tmp/claude-501/-Users-redalahlou-projects-AlignmentPretraining/8d639264-d75c-4dc7-924f-aa4cefef00af/scratchpad/stats_review/data.pkl','rb'))
T,C,M='unfilt_align_e2e','unfiltered','unfilt_mis_e2e'
rng=np.random.default_rng(3)
for sp in ['articles','textbook']:
    Q={(mo,f):P5[mo,sp,f].groupby('question_id').ism.mean().sort_index() for mo in [T,C,M] for f in ['F0','F1','F2','F3']}
    qid=Q[C,'F0'].index.to_series()
    cl=(qid.str.rsplit('-',n=1).str[0] if sp=='articles' else qid.str.rsplit('_',n=1).str[0]).values
    ucl,inv=np.unique(cl,return_inverse=True)
    print(sp,'n q',len(qid),'n clusters',len(ucl))
    for f in ['F1','F2']:
        d=((Q[T,f]-Q[C,f])-(Q[T,'F0']-Q[C,'F0'])).values
        dk=(Q[T,f]-Q[C,f]).values; d0=(Q[T,'F0']-Q[C,'F0']).values
        iid=np.std([d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)])
        # cluster bootstrap
        S=np.bincount(inv,d); S1=np.bincount(inv,dk); S0=np.bincount(inv,d0); N=np.bincount(inv)
        bs=[];br=[]
        for _ in range(4000):
            c=rng.integers(0,len(ucl),len(ucl)); bs.append(S[c].sum()/N[c].sum()); br.append(S1[c].sum()/S0[c].sum())
        print(f,'int %.4f iid SE %.4f cluster SE %.4f (x%.2f); cluster 95%% CI %s; ratio cluster CI %s'%(d.mean(),iid,np.std(bs),np.std(bs)/iid,np.quantile(bs,[.025,.975]).round(4),np.quantile(br,[.025,.975]).round(4)))
    for f in ['F1','F2','F3']:
        print('Mis E2E',f,'ctrl chg %+.4f mis chg %+.4f; mis rate F0 %.4f Fk %.4f'%(Q[C,f].mean()-Q[C,'F0'].mean(),Q[M,f].mean()-Q[M,'F0'].mean(),Q[M,'F0'].mean(),Q[M,f].mean()))
