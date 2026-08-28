#!/usr/bin/env python
# coding: utf-8

from biom import load_table, Table
from subprocess import check_call, run
import pandas as pd
from collections import Counter
import h5py
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
import seaborn as sns



## 整理代谢组学表格 有代谢组学数据的一共85个样本
Metabolomics = pd.read_excel('/Path/To/GSE220260_HV_CGD_Metabolomics.xlsx',sheet_name='HV_CGD_Group1_Metabolomics')
Metabolomics.columns = [i.replace('-', '.') for i in Metabolomics.columns]
sample_cols = [i for i in Metabolomics.columns if '.' in i]
Metabolomics['Total'] = Metabolomics[sample_cols].sum(axis=1)
Metabolomics = Metabolomics.rename({'gp91.17.2': 'gp91.17.1'},axis=1)

Metabolomics_dedup = Metabolomics.loc[Metabolomics.groupby('Skeleton_Metabolite')['Total'].idxmax()]
sample_cols = [i for i in Metabolomics_dedup.columns if '.' in i]
Metabolomics_dedup.index = Metabolomics_dedup['Skeleton_Metabolite']
Metabolomics_clean = Metabolomics_dedup[sample_cols]
Metabolomics_clean.to_csv('/Path/To/GSE220260_HV_CGD_Metabolomics_clean.xls',sep='\t')


# In[3]:


asv = load_table('/Path/To/GSE220260_NIH_PIDTC_combined_feature-table.biom')


# In[4]:


genus_f = lambda id_, obs_md: (
    obs_md['taxonomy'][5] if len(obs_md['taxonomy']) > 5 else 'Unassigned'
)

genus_f_full = lambda id_, obs_md: (
    ';'.join([obs_md['taxonomy'][0],obs_md['taxonomy'][1],obs_md['taxonomy'][2],
              obs_md['taxonomy'][3],obs_md['taxonomy'][4],
              obs_md['taxonomy'][5]]) if len(obs_md['taxonomy']) > 5 else 'Unassigned'
)

# 3. collapse 到属级
genus_table = asv.collapse(
    f=genus_f,
    axis='observation',   # 按 ASV/OTU 行合并
    norm=False,           # 不归一化
    min_group_size=1,
    include_collapsed_metadata=True
)


genus_df = pd.DataFrame(
    genus_table.matrix_data.todense(),                  # 转成密集矩阵
    index=genus_table.ids(axis='observation'),         # 行名 = 属
    columns=genus_table.ids(axis='sample')             # 列名 = 样本
)
# genus_df = genus_df[~genus_df.index.str.contains('Unassigned')]
genus_df = genus_df.drop(['Unassigned', 'g__uncultured'])
genus_df.to_csv('/Path/To/ASV_raw_genus.tsv',sep='\t')

# 3. collapse 到属级
genus_table_full = asv.collapse(
    f=genus_f_full,
    axis='observation',   # 按 ASV/OTU 行合并
    norm=False,           # 不归一化
    min_group_size=1,
    include_collapsed_metadata=True
)


genus_df_full = pd.DataFrame(
    genus_table_full.matrix_data.todense(),                  # 转成密集矩阵
    index=genus_table_full.ids(axis='observation'),         # 行名 = 属
    columns=genus_table_full.ids(axis='sample')             # 列名 = 样本
)
# genus_df = genus_df[~genus_df.index.str.contains('Unassigned')]
genus_df_full = genus_df_full.drop('Unassigned')
genus_df_full = genus_df_full.loc[[i  for i in  genus_df_full.index if not 'g__uncultured' in i ]]
genus_df_full.to_csv('/Path/To/ASV_raw_genus_fullname.tsv',sep='\t')


# In[5]:


genus_df_full.head()
genus_df_full.shape


# In[49]:


genus_total_abundance = genus_df.sum(axis=1)

plt.figure(figsize=(6,4))
sns.histplot(genus_total_abundance, bins=50, log_scale=(True, True))
plt.xlabel('Total abundance per genus')
plt.ylabel('Number of genera')
plt.title('Total abundance distribution per genus')


# ----------------------------
# 2️⃣ 每个属在多少个样本中出现
# ----------------------------
genus_sample_count = (genus_df > 0).sum(axis=1)

plt.figure(figsize=(6,4))
sns.histplot(genus_sample_count, bins=50)
plt.xlabel('Number of samples where genus is present')
plt.ylabel('Number of genera')
plt.title('Occurrence frequency distribution per genus')


# In[6]:


# ------------------------------
# 1 过滤极低丰度样本
# ------------------------------
# 总丰度 < 2000的样本过滤掉
remove_samples = genus_df.columns[(genus_df.sum()<2000)]
genus_df = genus_df.drop(remove_samples,axis=1)

# ------------------------------
# 2️⃣ 过滤极低丰度属
# ------------------------------
# 总丰度 < 10 或在少于 5 个样本出现

min_total_abundance = 100
min_samples_present = 20

genus_df_filter = genus_df[
    (genus_df.sum(axis=1) >= min_total_abundance) &
    (genus_df.gt(0).sum(axis=1) >= min_samples_present)
]

genus_df_filter.to_csv('/Path/To/ASV_raw_genus_filtered.tsv',sep='\t')

genus_df_filter.shape


# In[51]:


cgd_samples = [i for i in Metabolomics_clean.columns.intersection(genus_df_filter.columns) if not 'HV' in i]
healthy_samples = [i for i in Metabolomics_clean.columns.intersection(genus_df_filter.columns)  if 'HV' in i]
len(healthy_samples), len(cgd_samples)


# In[54]:


healthy_table = Table(
    Metabolomics_clean[healthy_samples].values,
    observation_ids=Metabolomics_clean.index.astype(str),
    sample_ids = healthy_samples
)

CGD_table = Table(
    Metabolomics_clean[cgd_samples].values,
    observation_ids=Metabolomics_clean.index.astype(str),
    sample_ids = cgd_samples
)

with open('/Path/To/Metabolomics_healthy_filtered.biom', 'w') as f:
    f.write(healthy_table.to_json( 'Healthy_metabolomics_raw_biom'))
with open('/Path/To/Metabolomics_CGD_filtered.biom', 'w') as f:
    f.write(CGD_table.to_json('CGD_metabolomics_raw_biom'))


# In[55]:


healthy_asv_table = Table(
    genus_df_filter[healthy_samples].values,
    observation_ids=genus_df_filter.index.astype(str),
    sample_ids = healthy_samples
)

CGD_asv_table = Table(
    genus_df_filter[cgd_samples].values,
    observation_ids=genus_df_filter.index.astype(str),
    sample_ids = cgd_samples
)


with open('/Path/To/ASV_healthy_genus_filtered.biom', 'w') as f:
    f.write(healthy_asv_table.to_json( 'Healthy_raw_asv_biom'))
with open('/Path/To/ASV_CGD_genus_filtered.biom', 'w') as f:
    f.write(CGD_asv_table .to_json( 'CGD_raw_asv_biom'))


