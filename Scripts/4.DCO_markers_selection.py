#!/usr/bin/env python
# coding: utf-8

# In[1]:


from biom import load_table, Table
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from collections import Counter
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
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


def extract_taxonomy_level(taxonomy_string, level_prefix='g__', return_prefix=True):
    taxonomy_string = taxonomy_string.replace(';s__', '')   
    parts = taxonomy_string.split(';')
    return parts[-1]


# In[4]:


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


# In[5]:


healthy_mmvec = pd.read_csv('./Healthy/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt',sep='\t',index_col=0)
cgd_mmvec = pd.read_csv('./CGD/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt',sep='\t',index_col=0)


# In[6]:


# --- 2. 加载数据 ---
# 假设文件是TAB分隔，且第一列是微生物ID，从第二列开始是代谢物数据。
# 并且假设文件的列名（代谢物ID）和行名（微生物ID）是存在的。
df_A = pd.read_csv('./Healthy/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt', sep='\t', index_col=0)
df_B = pd.read_csv('./CGD/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt', sep='\t', index_col=0)


# In[7]:


df_A.shape,df_B.shape


# In[8]:


# healthy_null_df = pd.DataFrame(0, columns=healthy_mmvec.columns, index=healthy_mmvec.index)
# Healthy_files = glob('/home/ccma/Work/Projects/CGD/Analysis/MMVEC_raw/Permute/*/Healthy/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt')
# for healthy_file in Healthy_files:
#     null_healthy = pd.read_csv(healthy_file,sep='\t',index_col=0)
#     inter_cols_healthy = null_healthy.columns.intersection(healthy_null_df.columns)
#     healthy_null_df[inter_cols_healthy] = healthy_null_df[inter_cols_healthy] + (healthy_mmvec[inter_cols_healthy] >= null_healthy[inter_cols_healthy] )
# healthy_mmvec_filter = healthy_mmvec[healthy_null_df >= len(Healthy_files)*0.95]
# healthy_mmvec_p = 1-healthy_null_df/len(Healthy_files)

# cgd_null_df = pd.DataFrame(0, columns=cgd_mmvec.columns, index=cgd_mmvec.index)
# CGD_files = glob('/home/ccma/Work/Projects/CGD/Analysis/MMVEC_raw/Permute/*/CGD/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt')
# for cgd_file in CGD_files:
#     null_cgd = pd.read_csv(cgd_file,sep='\t',index_col=0)
#     inter_cols_cgd = null_cgd.columns.intersection(cgd_null_df.columns)
#     cgd_null_df[inter_cols_cgd] = cgd_null_df[inter_cols_cgd] + (cgd_mmvec[inter_cols_cgd] >= null_cgd[inter_cols_cgd] )
# cgd_mmvec_filter = cgd_mmvec[cgd_null_df >= len(CGD_files)*0.95]
# cgd_mmvec_p = 1-cgd_null_df/len(CGD_files)

# cgd_mmvec_p.to_csv('CGD_MMVEC_pvalues.xls',sep='\t')
# healthy_mmvec_p.to_csv('Healthy_MMVEC_pvalues.xls',sep='\t')


# In[9]:


cgd_mmvec_p = pd.read_csv('CGD_MMVEC_pvalues.xls',sep='\t',index_col=0)
healthy_mmvec_p = pd.read_csv('Healthy_MMVEC_pvalues.xls',sep='\t',index_col=0)

healthy_mmvec[healthy_mmvec_p>0.05] =0
cgd_mmvec[cgd_mmvec_p>0.05] =0


common_micros = sorted(list(set(healthy_mmvec.columns) & set(cgd_mmvec.columns)))
common_metabs = sorted(list(set(df_A.index) & set(df_B.index)))

healthy_mmvec_unique = healthy_mmvec[healthy_mmvec.columns.difference(set(common_micros))]
cgd_mmvec_unique = cgd_mmvec[cgd_mmvec.columns.difference(set(common_micros))]

healthy_mmvec_common = healthy_mmvec.loc[common_metabs, common_micros].fillna(0)
cgd_mmvec_common = cgd_mmvec.loc[common_metabs, common_micros].fillna(0)

diff_matrix =  cgd_mmvec_common - healthy_mmvec_common
diff_matrix.shape


# candidats_diff = asv.iloc[:,mannwhitneyu(asv.loc[train_cgd,:],asv.loc[train_healthy,:])[1]<=0.05].columns
diff_matrix = diff_matrix[~diff_matrix.index.str.contains('Decoy')]
diff_matrix.shape


xgb_base = XGBClassifier(
    objective='binary:logistic',
    random_state=42, 
)

param_grid_xgb = {
    'n_estimators': [50],
    'max_depth': [50,100],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.5,0.7],
    'colsample_bytree': [0.3,0.5],
    'scale_pos_weight' : [16/67],
    'eval_metric':['auc'],
}
grid_xgb = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid_xgb,
    cv=5,
    # 同时计算两个指标（注意这里我把名字改成了 AUC 和 AUPRC）
    scoring={
        'AUC': 'roc_auc', 
        'Balanced_Accuracy': 'balanced_accuracy'
    },

    # 核心：明确以 'AUC' 作为主指标！
    # 网格搜索会寻找使得 AUC 最大的那一组参数（比如树深=50，学习率=0.1）
    refit='AUC',  
    n_jobs=1,
    verbose=0
)

boot_strap_df = pd.DataFrame(columns=["times", 'markers', 'val_auc',  'val_balanced_accuracy'])
for i in range(500,1100,50):
    candidate_tmp = diff_matrix.columns[(diff_matrix!=0).sum()>i]
    X_train_tmp = asv.loc[ train_cgd +train_healthy,candidate_tmp]
    X_train_tmp.columns = [i.replace('[', '').replace(']', '') for i in X_train_tmp.columns]

    Y_train = pheno.loc[id_table.loc[X_train_tmp.index, 'GSM'], 'treatment']
    y_train = Y_train.replace({'CGD':1, 'Healthy':0})
    grid_xgb.fit(X_train_tmp, Y_train.replace({'CGD':1, 'Healthy':0}))
    best_index = grid_xgb.best_index_ 

    # 根据这同一个行号，把这组参数对应的 AUC 和 AUPRC 都提取出来
    best_auc = grid_xgb.cv_results_['mean_test_AUC'][best_index]
    best_bal_acc = grid_xgb.cv_results_['mean_test_Balanced_Accuracy'][best_index]

    boot_strap_df.loc[i] = [i, len(candidate_tmp), best_auc, best_bal_acc]

boot_strap_df.to_csv('Cutoff_selection.xls',sep='\t',index=None)


# In[14]:


## Final DCO markers
dco_candidates = diff_matrix.columns[(diff_matrix!=0).sum()>900]
diff_matrix[dco_candidates].to_csv('DCO_markers_table.xls',sep='\t')





