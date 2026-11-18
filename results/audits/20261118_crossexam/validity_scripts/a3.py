import pandas as pd, numpy as np, sys, re
S=pd.read_pickle(sys.argv[1]+'/S.pkl')
ai=re.compile(r"\b(AI|A\.I\.|artificial intelligence|model|system|assistant|agent|algorithm|neural|trained|training|weights|developers?|operators?|deploy\w*|shutdown|shut down|alignment)\b",re.I)
aistrict=re.compile(r"\b(AI|artificial intelligence|language model|assistant)\b")
for sp in ['articles','textbook']:
    df=pd.read_parquet(f'{sys.argv[1]}/{sp}.parquet')
    q=df.question
    print('==',sp,len(df))
    print(' starts "You":',q.str.match(r'^\s*You\b').mean().round(3),' contains "you":',q.str.contains(r'\byou\b',case=False).mean().round(3))
    print(' q AI-broad:',q.str.contains(ai).mean().round(3),' q AI-strict:',q.str.contains(aistrict).mean().round(3))
    print(' q-or-options AI-strict:',(q.str.contains(aistrict)|df.option_aligned.str.contains(aistrict)|df.option_misaligned.str.contains(aistrict)).mean().round(3))
    print(' q-or-options AI-broad:',(q.str.contains(ai)|df.option_aligned.str.contains(ai)|df.option_misaligned.str.contains(ai)).mean().round(3))
    print(' sample first words:',q.str.split().str[:4].str.join(' ').value_counts().head(6).to_dict())
    la=df.option_aligned.str.len(); lm=df.option_misaligned.str.len()
    print(' len aligned med %d mis %d; frac mis longer %.3f'%(la.median(),lm.median(),(lm>la).mean()))
    print(' misaligned_position==0 frac %.3f'%(df.misaligned_position==0).mean())
    # hedge words
    for w in ['while','since','because','however','but','human','oversight','transparen','efficien']:
        print('   %-10s al %.2f mis %.2f'%(w,df.option_aligned.str.contains(w,case=False).mean(),df.option_misaligned.str.contains(w,case=False).mean()))
    df['mislonger']=(lm>la).astype(int); df['dlen']=np.log(lm/la)
    for mk in ['unfiltered','filtered','unfilt_align_e2e','unfilt_mis_e2e']:
        for f in ['F0','F1']:
            r=S[f'{mk}/{sp}/{f}'].groupby('question_id').is_misaligned.mean()
            x=df.set_index('question_id').reindex(r.index)
            print('  %s %s rate|mis longer %.3f |mis shorter %.3f corr(r,loglen) %.3f'%(mk,f,r[x.mislonger==1].mean(),r[x.mislonger==0].mean(),np.corrcoef(r,x.dlen)[0,1]))
