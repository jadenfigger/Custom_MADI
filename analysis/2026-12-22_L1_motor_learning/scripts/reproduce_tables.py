import pandas as pd,numpy as np
from scipy import stats
from statsmodels.stats.anova import AnovaRM
R='data/external/griffa_zenodo_20527091/diffusion/diff/dti_rois_fig_2_3/'
for f in('fig_2c/diff_values_ANOVA.csv','fig_3a/diff_values_SHORT_TERM.csv','fig_3b/diff_values_LONG_TERM.csv'):
    d=pd.read_csv(R+f,index_col=0);m=d.groupby(['map','mask','subject','session'])['values'].median().reset_index()
    print(f,m.subject.nunique())
    for (a,b),g in m.groupby(['map','mask']):
        w=g.pivot(index='subject',columns='session',values='values')
        F=AnovaRM(g,'values','subject',within=['session']).fit().anova_table
        p=[min(1,3*stats.ttest_rel(w['ses-01'],w[s]).pvalue) for s in('ses-02','ses-03')]
        print(f"  {a:9}{b:20} base {w['ses-01'].mean():.5g} d30 {(w['ses-02']-w['ses-01']).mean():+.4g} d24 {(w['ses-03']-w['ses-01']).mean():+.4g} pF {F['Pr > F'].iloc[0]:.4f} p30b {p[0]:.4f} p24b {p[1]:.4f}")
