from subprocess import check_call, run
from datetime import datetime

print(datetime.now(), 'Start healthy')
cmd_healthy = "mmvec paired-omics \
        --microbe-file /Path/To/ASV_healthy_genus_filtered.biom \
        --metabolite-file /Path/To/Metabolomics_healthy_filtered.biom \
        --summary-dir /Path/To/Healthy \
        --output-dir /Path/To/Healthy_output "
check_call(cmd_healthy, shell=True)
print(datetime.now(), 'Finish healthy')


print(datetime.now(), 'Start CGD')
cmd_cgd = "mmvec paired-omics \
        --microbe-file /Path/To/ASV_CGD_genus_filtered.biom\
        --metabolite-file /Path/To/Metabolomics_CGD_filtered.biom \
        --summary-dir /Path/To/MMVEC_raw/CGD \
        --output-dir /Path/To/CGD_output  "
check_call(cmd_cgd, shell=True)
print(datetime.now(), 'Finish CGD')
