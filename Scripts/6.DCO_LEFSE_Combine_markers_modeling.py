#!/usr/bin/env python
# coding: utf-8

# In[1]:


from biom import load_table, Table
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from collections import Counter
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, train_test_split,StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from scipy.stats import mannwhitneyu
import pickle
import random,os
random.seed(42)
np.random.seed(42)
pd.set_option('future.no_silent_downcasting', False)


# In[2]:


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(42)


# In[3]:


asv = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/Raw/ASV_raw_genus_filtered.tsv',sep='\t',index_col=0).T
asv =asv.apply(lambda x: x / x.sum(), axis=1)
asv_change = asv.copy()
asv_change.columns= asv_change.columns.str.replace(r'[^\w]', '_', regex=True)
Metabolomics_clean = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/GSE220260_HV_CGD_Metabolomics_clean.xls',sep='\t')
pheno = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/GSE220260_pheno.csv',index_col=0)
pheno.index = pheno['Sample Name']
id_table = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/GSE220260_ID_table.xls',sep='\t',index_col=1)
train_cgd = sorted(list(Metabolomics_clean.columns.intersection(set([i for i in asv.index if not 'HV' in i]))))
train_healthy = sorted(list(Metabolomics_clean.columns.intersection(set([i for i in asv.index if 'HV' in i]))))
test_samples = asv.index.difference(train_cgd +train_healthy)


# In[4]:


## DCO markers are the columns of 'Diff_mmvec_table.xls'
dco_markers = pd.read_csv('DCO_markers_table.xls',sep='\t',index_col=0).columns
lefse_markers = pd.read_csv('./LEFSE/LEFSE_top14_markers.tsv',sep='\t',index_col=0).columns
combine_markers = sorted(list(set(lefse_markers.append(dco_markers.str.replace(r'[^\w]', '_', regex=True)))))


# In[5]:


## DCO markers modeling
dco_train = asv.loc[ train_cgd +train_healthy,dco_markers]
dco_test= asv.loc[ test_samples, dco_markers]

Y_train = pheno.loc[id_table.loc[dco_train.index, 'GSM'], 'treatment']
Y_test = pheno.loc[id_table.loc[dco_test.index, 'GSM'] , 'treatment'].replace('CARRIER', 'Healthy').replace('DUOX', 'Healthy')

dco_train.columns = [i.replace('[', '').replace(']', '') for i in dco_train.columns]
dco_test.columns = [i.replace('[', '').replace(']', '') for i in dco_test.columns]

y_train = Y_train.replace({'CGD':1, 'Healthy':0})
y_test = Y_test.replace({'CGD':1, 'Healthy':0})

xgb_base = XGBClassifier(
    objective='binary:logistic',
    random_state=42, 
)

param_grid_xgb = {
    'n_estimators': [50],
    'max_depth': [10,50],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.5,0.7],
    'colsample_bytree': [0.3,0.5],
    'scale_pos_weight' : [16/67],
    'eval_metric':['auc'],
}

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_xgb = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid_xgb,
    cv=cv_strategy,
    scoring='roc_auc',
    n_jobs=1,
    verbose=1
)


grid_xgb.fit(dco_train, Y_train.replace({'CGD':1, 'Healthy':0}))
dco_model = grid_xgb.best_estimator_
dco_test_xgb = dco_model.predict(dco_test)
dco_test_xgb_score = dco_model.predict_proba(dco_test)[:,1]

dco_train_xgb = dco_model.predict(dco_train)
dco_train_xgb_score = dco_model.predict_proba(dco_train)[:,1]

acc_xgb_train = accuracy_score(Y_train.replace({'CGD':1, 'Healthy':0}), dco_train_xgb)
auc_xgb_train = roc_auc_score(Y_train.replace({'CGD':1, 'Healthy':0}), dco_train_xgb_score)

acc_xgb = accuracy_score(Y_test.replace({'CGD':1, 'Healthy':0}), dco_test_xgb)
auc_xgb = roc_auc_score(Y_test.replace({'CGD':1, 'Healthy':0}), dco_test_xgb_score)
print('Train ACC', acc_xgb_train , "Train AUC",auc_xgb_train)
print('ACC', acc_xgb, "AUC",auc_xgb)

dco_model.save_model('./DCO/XGBoost_model.json')
dco_train.to_csv('./DCO/dco_train.xls',sep='\t')
dco_test.to_csv('./DCO/dco_test.xls',sep='\t')

dco_scores = pd.Series(list(dco_train_xgb_score) +  list(dco_test_xgb_score), index=dco_train.index.append(dco_test.index))
dco_calls = pd.Series(list(dco_train_xgb) +  list(dco_test_xgb) , index=dco_train.index.append(dco_test.index))
dco_results = pd.concat([dco_scores, dco_calls ], axis=1)
dco_results.columns = ['Score', 'Call']
dco_results['SampleName'] = dco_results.index
dco_results['GSM'] = id_table.loc[dco_results.index, 'GSM']
dco_results.loc[dco_train.index, 'TrainTest'] = 'Train'
dco_results.loc[dco_test.index, 'TrainTest'] = 'Test'
dco_results.to_csv('./DCO/Results.xls',sep='\t')


# In[6]:


## DCO markers modeling
lefse_train = asv_change.loc[ train_cgd +train_healthy,lefse_markers]
lefse_test= asv_change.loc[ test_samples, lefse_markers]
lefse_train.columns = [i.replace('[', '').replace(']', '') for i in lefse_train.columns]
lefse_test.columns = [i.replace('[', '').replace(']', '') for i in lefse_test.columns]

grid_xgb.fit(lefse_train, Y_train.replace({'CGD':1, 'Healthy':0}))
lefse_model = grid_xgb.best_estimator_
lefse_test_xgb = lefse_model.predict(lefse_test)
lefse_test_xgb_score = lefse_model.predict_proba(lefse_test)[:,1]

lefse_train_xgb = lefse_model.predict(lefse_train)
lefse_train_xgb_score = lefse_model.predict_proba(lefse_train)[:,1]

acc_xgb_train = accuracy_score(Y_train.replace({'CGD':1, 'Healthy':0}), lefse_train_xgb)
auc_xgb_train = roc_auc_score(Y_train.replace({'CGD':1, 'Healthy':0}), lefse_train_xgb_score)

acc_xgb = accuracy_score(Y_test.replace({'CGD':1, 'Healthy':0}), lefse_test_xgb)
auc_xgb = roc_auc_score(Y_test.replace({'CGD':1, 'Healthy':0}), lefse_test_xgb_score)
print('Train ACC', acc_xgb_train , "Train AUC",auc_xgb_train)
print('ACC', acc_xgb, "AUC",auc_xgb)

lefse_model.save_model('./DCO/XGBoost_model.json')
lefse_train.to_csv('./DCO/lefse_train.xls',sep='\t')
lefse_test.to_csv('./DCO/lefse_test.xls',sep='\t')

lefse_scores = pd.Series(list(lefse_train_xgb_score) +  list(lefse_test_xgb_score), index=lefse_train.index.append(lefse_test.index))
lefse_calls = pd.Series(list(lefse_train_xgb) +  list(lefse_test_xgb) , index=lefse_train.index.append(lefse_test.index))
lefse_results = pd.concat([lefse_scores, lefse_calls ], axis=1)
lefse_results.columns = ['Score', 'Call']
lefse_results['SampleName'] = lefse_results.index
lefse_results['GSM'] = id_table.loc[lefse_results.index, 'GSM']
lefse_results.loc[lefse_train.index, 'TrainTest'] = 'Train'
lefse_results.loc[lefse_test.index, 'TrainTest'] = 'Test'
lefse_results.to_csv('./LEFSE/Results.xls',sep='\t')


# In[7]:


## DCO markers modeling
combine_train = asv_change.loc[ train_cgd +train_healthy,combine_markers]
combine_test= asv_change.loc[ test_samples, combine_markers]
combine_train.columns = [i.replace('[', '').replace(']', '') for i in combine_train.columns]
combine_test.columns = [i.replace('[', '').replace(']', '') for i in combine_test.columns]

grid_xgb.fit(combine_train, Y_train.replace({'CGD':1, 'Healthy':0}))
combine_model = grid_xgb.best_estimator_
combine_test_xgb = combine_model.predict(combine_test)
combine_test_xgb_score = combine_model.predict_proba(combine_test)[:,1]

combine_train_xgb = combine_model.predict(combine_train)
combine_train_xgb_score = combine_model.predict_proba(combine_train)[:,1]

acc_xgb_train = accuracy_score(Y_train.replace({'CGD':1, 'Healthy':0}), combine_train_xgb)
auc_xgb_train = roc_auc_score(Y_train.replace({'CGD':1, 'Healthy':0}), combine_train_xgb_score)

acc_xgb = accuracy_score(Y_test.replace({'CGD':1, 'Healthy':0}), combine_test_xgb)
auc_xgb = roc_auc_score(Y_test.replace({'CGD':1, 'Healthy':0}), combine_test_xgb_score)
print('Train ACC', acc_xgb_train , "Train AUC",auc_xgb_train)
print('ACC', acc_xgb, "AUC",auc_xgb)

combine_model.save_model('./DCO/XGBoost_model.json')
combine_train.to_csv('./DCO/combine_train.xls',sep='\t')
combine_test.to_csv('./DCO/combine_test.xls',sep='\t')

combine_scores = pd.Series(list(combine_train_xgb_score) +  list(combine_test_xgb_score), index=combine_train.index.append(combine_test.index))
combine_calls = pd.Series(list(combine_train_xgb) +  list(combine_test_xgb) , index=combine_train.index.append(combine_test.index))
combine_results = pd.concat([combine_scores, combine_calls ], axis=1)
combine_results.columns = ['Score', 'Call']
combine_results['SampleName'] = combine_results.index
combine_results['GSM'] = id_table.loc[combine_results.index, 'GSM']
combine_results.loc[combine_train.index, 'TrainTest'] = 'Train'
combine_results.loc[combine_test.index, 'TrainTest'] = 'Test'
combine_results.to_csv('./Combine/Results.xls',sep='\t')


# In[8]:


combine_markers

