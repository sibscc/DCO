#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from scipy.stats import kruskal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold
import numpy as np
import random, os
import lefse


# In[2]:


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(1)


# In[3]:


asv = pd.read_csv('/Path/To/ASV_raw_genus_filtered.tsv',sep='\t',index_col=0)
asv =asv.apply(lambda x: x / x.sum(), axis=0)
asv_change = asv.copy()
asv_change.index = asv_change.index.str.replace(r'[^\w]', '_', regex=True)
pheno = pd.read_csv('/Path/To/GSE220260_pheno.csv',index_col=0)
pheno.index = pheno['Sample Name']
Metabolomics_clean = pd.read_csv('/Path/To/GSE220260_HV_CGD_Metabolomics_clean.xls',sep='\t')

id_table = pd.read_csv('/Path/To/GSE220260_ID_table.xls',sep='\t',index_col=1)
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
os.system("lefse_run.py ./LEFSE/LEFSE_train.in ./LEFSE/LEFSE_train.res")
lefse_res = pd.read_csv("./LEFSE/LEFSE_train.res",header=None, sep='\t')


lefse_res = lefse_res.loc[~lefse_res.iloc[:,3].isnull()]
lefse_res =lefse_res.sort_values(by=lefse_res.columns[3], ascending=False)
lefse_res.columns = ['Genus', 'Mean', 'Group', 'LDA', 'P-value']
lefse_res = lefse_res.set_index('Genus')


# In[7]:


candidate = lefse_res.index[:14]
lefse_res.loc[candidate].to_csv('./LEFSE/LEFSE_top14_markers_stats.tsv',sep='\t')
asv_change.loc[candidate].T.to_csv('./LEFSE/LEFSE_top14_markers.tsv',sep='\t')


# In[8]:


candidate

