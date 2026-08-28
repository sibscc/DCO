#!/usr/bin/env python
# coding: utf-8

# In[54]:


from biom import load_table, Table
from subprocess import check_call, run
import pandas as pd
from collections import Counter
import h5py, os
from datetime import datetime
import random
random.seed(1)

outdir = '/home/ccma/Work/Projects/CGD/Analysis/MMVEC_raw/Permute/'
os.makedirs(outdir, exist_ok=True)

asv = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/Raw/ASV_raw_genus_filtered.tsv',sep='\t',index_col=0)

## 整理代谢组学表格 有代谢组学数据的一共85个样本
Metabolomics = pd.read_csv('/home/ccma/Work/Projects/CGD/Data/GSE220260_HV_CGD_Metabolomics_clean.xls',index_col=0,sep='\t')
Metabolomics_filtered = Metabolomics[Metabolomics.columns.intersection(asv.columns)]


CGD = [i for i in Metabolomics_filtered.columns if not 'HV' in i]
Healthy = [i for i in Metabolomics_filtered.columns if 'HV' in i]

cgd_samples = random.sample(list(CGD ), 34) + random.choices(list(Healthy), k=33)
healthy_samples = random.sample(list(CGD ), 8) + random.sample(list(Healthy), k=8)

for permute in range(1000):
    print(datetime.now(), 'Time', permute, 'start')
    permute_dir = os.path.join(outdir, 'Permute_'+str(permute))
    os.makedirs(permute_dir, exist_ok=True)

    healthy_meta_biom = permute_dir + '/Metabolomics_healthy_'+str(permute)+'.biom'
    cgd_meta_biom = permute_dir +'/Metabolomics_CGD_'+str(permute)+'.biom'
    healthy_micro_biom = permute_dir +'/ASV_healthy_'+str(permute)+'.biom'
    cgd_micro_biom = permute_dir +'/ASV_CGD_'+str(permute)+'.biom'

    check_file = permute_dir +'/CGD/latent_dim_3_input_prior_1.00_output_prior_1.00_beta1_0.90_beta2_0.95_ranks.txt'  
    if os.path.isfile(check_file):
        continue
#     cgd_samples = random.sample(list(micro_meta_pheno.index), sum(micro_meta_pheno.treatment=='CGD'))
#     healthy_samples = micro_meta_pheno.index.difference(set(cgd_samples))
#     cgd_samples = random.sample(list(micro_meta_pheno.index), sum(micro_meta_pheno.treatment=='CGD'))
#   healthy_samples = micro_meta_pheno.index.difference(set(cgd_samples))
    cgd_samples = random.sample(list(CGD ), 34) + random.choices(list(Healthy), k=33)
    healthy_samples = random.sample(list(CGD ), 8) + random.sample(list(Healthy), k=8)

    healthy_table = Table(
        Metabolomics_filtered[healthy_samples].values,
        observation_ids=Metabolomics_filtered.index.astype(str),
        sample_ids = healthy_samples
    )

    CGD_table = Table(
        Metabolomics_filtered[cgd_samples].values,
        observation_ids=Metabolomics_filtered.index.astype(str),
        sample_ids = ['Sample_'+ str(i) for i in range(67)]#cgd_samples
    )

    with open(healthy_meta_biom, 'w') as f:
        f.write(healthy_table.to_json( 'Healthy_metabolomics_biom'))
    with open(cgd_meta_biom , 'w') as f:
        f.write(CGD_table.to_json('CGD_metabolomics_biom'))

#     healthy_asv = asv.filter(healthy_samples, axis='sample', inplace=False)
#     cgd_asv = asv.filter(cgd_samples, axis='sample', inplace=False)

    asv_table = asv

    healthy_asv_table = Table(
        asv_table[healthy_samples].values,
        observation_ids=asv_table.index.astype(str),
        sample_ids = healthy_samples
    )

    CGD_asv_table = Table(
        asv_table[cgd_samples].values,
        observation_ids=asv_table.index.astype(str),
        sample_ids = ['Sample_'+ str(i) for i in range(67)]
    )


    with open(healthy_micro_biom , 'w') as f:
        f.write(healthy_asv_table.to_json( 'Healthy_asv_biom'))
    with open(cgd_micro_biom, 'w') as f:
        f.write(CGD_asv_table.to_json( 'CGD_asv_biom'))

    print(datetime.now(), 'Start healthy')
    cmd_healthy = f"mmvec paired-omics \
            --microbe-file {healthy_micro_biom} \
            --metabolite-file {healthy_meta_biom} \
            --summary-dir {permute_dir}/Healthy \
            --min-feature-count 0 "
    check_call(cmd_healthy, shell=True)
    print(datetime.now(), 'Finish healthy')


    print(datetime.now(), 'Start CGD')
    cmd_cgd = f"mmvec paired-omics \
            --microbe-file {cgd_micro_biom} \
            --metabolite-file {cgd_meta_biom} \
            --summary-dir {permute_dir}/CGD \
            --min-feature-count 0 "
    check_call(cmd_cgd, shell=True)
    print(datetime.now(), 'Finish CGD')
    print(datetime.now(), 'Time', permute, 'end')

