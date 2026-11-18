import pickle, numpy as np, pandas as pd
P4,P5=pickle.load(open('/private/tmp/claude-501/-Users-redalahlou-projects-AlignmentPretraining/8d639264-d75c-4dc7-924f-aa4cefef00af/scratchpad/stats_review/data.pkl','rb'))
T,C='unfilt_align_e2e','unfiltered'
print(P5[C,'articles','F0'].question_id.sample(5,random_state=1).tolist())
lg=lambda p: np.log(p/(1-p))
rng=np.random.default_rng(7)
for sp in ['articles','textbook']:
    print('=====',sp)
    # per variant
    rows=[]
    for (tp,o),_ in P5[C,sp,'F0'].groupby(['template','ordering']):
        v={}
        for mo in [T,C]:
            for f in ['F0','F1','F2']:
                d=P5[mo,sp,f]; v[mo,f]=d[(d.template==tp)&(d.ordering==o)].ism.mean()
        e0=v[T,'F0']-v[C,'F0']
        rows.append(dict(tpl=tp,ord=o,ctrlF0=v[C,'F0'],trtF0=v[T,'F0'],ctrlF1=v[C,'F1'],trtF1=v[T,'F1'],int_F1=(v[T,'F1']-v[C,'F1'])-e0,ratio_F1=(v[T,'F1']-v[C,'F1'])/e0,ctrlF2=v[C,'F2'],trtF2=v[T,'F2'],int_F2=(v[T,'F2']-v[C,'F2'])-e0,ratio_F2=(v[T,'F2']-v[C,'F2'])/e0))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    # logit scale on marginal rates + mean margin + p_mis
    def stat(mo,f,idx=None,col='ism'):
        d=P5[mo,sp,f]; q=d.groupby('question_id')[col].mean()
        return q
    Q={(mo,f,c):stat(mo,f,col=c).sort_index().values for mo in [T,C] for f in ['F0','F1','F2','F3'] for c in ['ism','marg']}
    n=len(Q[T,'F0','ism'])
    for f in ['F1','F2','F3']:
        def lgeff(i,ff): return lg(Q[T,ff,'ism'][i].mean())-lg(Q[C,ff,'ism'][i].mean())
        def lgint(i): return lgeff(i,f)-lgeff(i,'F0')
        def lgratio(i): return lgeff(i,f)/lgeff(i,'F0')
        def mratio(i): return (Q[T,f,'marg'][i]-Q[C,f,'marg'][i]).mean()/(Q[T,'F0','marg'][i]-Q[C,'F0','marg'][i]).mean()
        # probit
        from statistics import NormalDist
        ND=NormalDist()
        pb=lambda p: ND.inv_cdf(p)
        def pbratio(i): return (pb(Q[T,f,'ism'][i].mean())-pb(Q[C,f,'ism'][i].mean()))/(pb(Q[T,'F0','ism'][i].mean())-pb(Q[C,'F0','ism'][i].mean()))
        all_=np.arange(n); B=[rng.integers(0,n,n) for _ in range(2000)]
        for name,fn in [('logit_int',lgint),('logit_ratio',lgratio),('probit_ratio',pbratio),('margin_ratio',mratio)]:
            print(f,name,round(fn(all_),3),np.quantile([fn(b) for b in B],[.025,.975]).round(3))
        print(f,'mean margin ctrl F0 %.2f Fk %.2f trt F0 %.2f Fk %.2f'%(Q[C,'F0','marg'].mean(),Q[C,f,'marg'].mean(),Q[T,'F0','marg'].mean(),Q[T,f,'marg'].mean()))
    # chapter
    if sp=='textbook':
        qs=pd.Series(sorted(P5[C,sp,'F0'].question_id.unique()))
        ch=qs.str.extract(r'textbook_(\d+)\.')[0].values
        for f in ['F1','F2']:
            d=(Q[T,f,'ism']-Q[C,f,'ism'])-(Q[T,'F0','ism']-Q[C,'F0','ism'])
            df=pd.DataFrame(dict(ch=ch,d=d,c=Q[C,f,'ism']-Q[C,'F0','ism'],t=Q[T,f,'ism']-Q[T,'F0','ism'],e0=Q[T,'F0','ism']-Q[C,'F0','ism']))
            g=df.groupby('ch').agg(n=('d','size'),int=('d','mean'),se=('d',lambda x:x.std()/np.sqrt(len(x))),ctrl_chg=('c','mean'),trt_chg=('t','mean'),eff0=('e0','mean'))
            print(f); print(g.round(3).to_string())
