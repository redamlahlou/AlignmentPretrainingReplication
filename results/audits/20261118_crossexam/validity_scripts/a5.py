import pandas as pd, sys
S=pd.read_pickle(sys.argv[1]+'/S.pkl')
for sp in ['articles','textbook']:
  for f in ['F1','F2']:
    t=lambda m,fr: S[f'{m}/{sp}/{fr}'].groupby(['template','ordering']).is_misaligned.mean()
    i=(t('unfilt_align_e2e',f)-t('unfiltered',f))-(t('unfilt_align_e2e','F0')-t('unfiltered','F0'))
    c=t('unfiltered',f)-t('unfiltered','F0')
    print(sp,f,'interaction per variant',i.round(3).values,' ctrl change',c.round(3).values)
