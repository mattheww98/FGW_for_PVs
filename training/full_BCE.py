import os
import pandas as pd
from multi_bce import MultiBCEProcessor
import json
import numpy as np

all_results = []
if __name__ == "__main__":
    training_set_size = 4346
    n_random_subsets = 1
    n_cores = 39
    featurisations = ['skip','rand', 'crys', 'magp', 'oliy']
    distances = ['cosine','cityblock', 'euclidean']
    alphas = np.linspace(0,1,21)
    base_dir = '/home/uccaahw/Scratch/projects/FGW_project/calcs_for_harry/'
    mbce = MultiBCEProcessor(featurisations=featurisations, 
                             distances=distances,
                             alphas=alphas, 
                             training_set_size=training_set_size,
                             n_random_subsets=n_random_subsets,
                             base_dir = base_dir)
    mbce_results = mbce.process_all_jobs(n_processes=n_cores)
    all_results.append(mbce_results)
    final_results = pd.concat(all_results, ignore_index=True)
    final_results.to_csv(f'BCE_{training_set_size}.csv', index = False)
