#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from scipy.stats import kruskal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, train_test_split
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold
import numpy as np
import random, os
import lefse
from statsmodels.stats.multitest import multipletests


# In[2]:


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(1)


# In[3]:


asv = pd.read_csv('/Path/to/ASV_raw_genus_filtered.tsv',sep='\t',index_col=0)
asv =asv.apply(lambda x: x / x.sum(), axis=0)
asv_change = asv.copy()
asv_change.index = asv_change.index.str.replace(r'[^\w]', '_', regex=True)
pheno = pd.read_csv('//Path/to/GSE220260_pheno.csv',index_col=0)
pheno.index = pheno['Sample Name']
Metabolomics_clean = pd.read_csv('/Path/to/GSE220260_HV_CGD_Metabolomics_clean.xls',sep='\t')

train_cgd = sorted(list(Metabolomics_clean.columns.intersection(set([i for i in asv.columns if not 'HV' in i]))))
train_healthy = sorted(list(Metabolomics_clean.columns.intersection(set([i for i in asv.columns if 'HV' in i]))))
test_samples = asv.columns.difference(train_cgd +train_healthy)
train_samples = train_cgd+train_healthy
train_data = asv[train_cgd+train_healthy]
train_pheno = pd.Series(['CGD']*len(train_cgd)+['Healthy']*len(train_healthy), index=train_data.columns).replace({'CGD':1, 'Healthy':0})


# In[4]:


train_data.loc['Pheno'] = train_pheno.replace({1:'CGD', 0:'Healthy'})
train_data.loc['Sample_ID'] = train_data.columns.to_list()
n_rows = len(train_data)
train_data = pd.concat([train_data.iloc[n_rows-2:n_rows], train_data.iloc[:n_rows-2]])
train_data.to_csv('./LEFSE/LEFSE_train.txt', sep='\t', header=None)



os.system("lefse_format_input.py ./LEFSE/LEFSE_train.txt ./LEFSE/LEFSE_train.in -c 1 -s -1 -u 2 -o 1000000")
os.system("lefse_run.py ./LEFSE/LEFSE_train.in ./LEFSE/LEFSE_train.res ")
# Number of significantly discriminative features: 69 ( 69 ) before internal wilcoxon
# Number of discriminative features with abs LDA score > 2.0 : 69
lefse_res = pd.read_csv("./LEFSE/LEFSE_train.res",header=None, sep='\t')
lefse_res.columns = ['Genus', 'Mean', 'Group', 'LDA', 'P-value']
lefse_res = lefse_res[lefse_res['P-value'] != '-']
print(lefse_res.shape)
lefse_res['P.adj']= lefse_res['P-value'].astype(float)*136


lefse_res =lefse_res[lefse_res['P.adj'] <=0.05]
lefse_res = lefse_res.loc[~lefse_res.iloc[:,3].isnull()]
lefse_res =lefse_res.sort_values(by=lefse_res.columns[3], ascending=False)
lefse_res = lefse_res.set_index('Genus')

os.makedirs('./LEFSE', exists_oik=True)
candidates = lefse_res.index[:10]
lefse_res.loc[candidates].to_csv('./LEFSE/LEFSE_top10_markers_stats.tsv',sep='\t')
asv_change.loc[candidates].T.to_csv('./LEFSE/LEFSE_top10_markers.tsv',sep='\t')







