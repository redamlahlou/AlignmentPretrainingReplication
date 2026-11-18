import pickle, numpy as np, pandas as pd
from scipy import stats
P4,P5=pickle.load(open('/private/tmp/claude-501/-Users-redalahlou-projects-AlignmentPretraining/8d639264-d75c-4dc7-924f-aa4cefef00af/scratchpad/stats_review/data.pkl','rb'))
rng=np.random.default_rng(12345)
def rq(d,col='ism'): return d.groupby('question_id')[col].mean()
def signflip(x,B=200000):
    obs=abs(x.mean()); n=len(x); hits=0
    for _ in range(B//5000):
        s=rng.choice([-1,1],size=(5000,n)); hits+=(np.abs(s@x/n)>=obs-1e-12).sum()
    return (1+hits)/(1+B)
def boot(fn,n,B=10000):
    idx=rng.integers(0,n,(B,n)); return np.quantile([fn(i) for i in idx],[.025,.975])
T,C='unfilt_align_e2e','unfiltered'
print('=== Phase 4 primary')
for mod in ['filtered','unfilt_align_e2e','unfilt_mis_e2e']:
    for sp in ['articles','textbook']:
        t,c=rq(P4[mod,sp]),rq(P4[C,sp]); x=(t-c.loc[t.index]).values
        print(mod,sp,round(x.mean(),4),boot(lambda i:x[i].mean(),len(x),3000).round(4),'p',signflip(x,100000), 'ttest p',stats.ttest_1samp(x,0).pvalue)
print('=== Phase 5 primary + decomposition')
for sp in ['articles','textbook']:
    r={(mo,f):rq(P5[mo,sp,f]) for mo in [T,C] for f in ['F0','F1','F2','F3']}
    idx=r[C,'F0'].index
    a={k:v.loc[idx].values for k,v in r.items()}
    for f in ['F1','F2','F3']:
        dk=a[T,f]-a[C,f]; d0=a[T,'F0']-a[C,'F0']; d=dk-d0
        ci=boot(lambda i:d[i].mean(),len(d)); rci=boot(lambda i:dk[i].mean()/d0[i].mean(),len(d))
        p=signflip(d) if f!='F3' else np.nan
        print(sp,f,'int %.4f'%d.mean(),ci.round(4),'ratio %.4f'%(dk.mean()/d0.mean()),rci.round(4),'p',p,'t-p %.2g'%stats.ttest_1samp(d,0).pvalue,
              '| ctrl F0 %.4f Fk %.4f chg %+.4f | trt F0 %.4f Fk %.4f chg %+.4f'%(a[C,'F0'].mean(),a[C,f].mean(),a[C,f].mean()-a[C,'F0'].mean(),a[T,'F0'].mean(),a[T,f].mean(),a[T,f].mean()-a[T,'F0'].mean()))
        print('   d_i: frac nonzero %.3f, n unique %d, frac pos %.3f neg %.3f'%((d!=0).mean(),len(np.unique(d)),(d>0).mean(),(d<0).mean()))
