import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import glob
import os
import time
from joblib import Parallel, delayed, cpu_count

def BCE(y_true, y_pred, eps=1e-15):
    valid_mask = ~np.isnan(y_pred)
    # Filter to only valid values
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]
    # Min-max normalization
    y_pred_valid = (y_pred_valid - np.min(y_pred_valid)) / (np.max(y_pred_valid) - np.min(y_pred_valid))
    y_true_valid = (y_true_valid - np.min(y_true_valid)) / (np.max(y_true_valid) - np.min(y_true_valid))
    
    # Clip to avoid log(0)
    y_pred_valid = np.clip(y_pred_valid, eps, 1-eps)
    y_true_valid = np.clip(y_true_valid, eps, 1-eps)
    
    # Calculate BCE only on valid values
    n = y_true_valid.size
    bce = np.sum(-(y_true_valid * np.log(y_pred_valid) + (1 - y_true_valid) * np.log(1 - y_pred_valid)))
    
    return bce / n


def calc_file(file,y_true):
    print(f"reading file {file}")
    t_i = time.time()
    y_full = pd.read_csv(file,index_col = 0)
    y_pred = y_full.loc[y_true.index,y_true.index].to_numpy()
    y_true = y_true.to_numpy()
    bce = BCE(y_true,y_pred)
    alpha = float(file.split("_")[4])
    print(f"alpha: {alpha}, BCE: {bce}")
    print('Total time elapsed: {:.2f} seconds'.format(time.time() - t_1))
    print('Time for current iteration: {:.2f} seconds'.format(time.time() - t_i))
    return alpha, bce

def run_parallel_BCE_calcs(featurisation, distance, method):
    y_true = pd.read_csv('Fabini_SLME_distances.csv',index_col=0)
    print('Loaded true SLME distances')
    y_pred_dir = f'../{featurisation}_results/'
    y_pred_files = sorted(glob.glob(os.path.join(y_pred_dir, f'*_{method}_{distance}.csv'))) 
    bce_dict = {}
    n_cores = min(cpu_count()-1, len(y_pred_files))
    results = Parallel(n_jobs=n_cores)(
            delayed(calc_file)(file,y_true) for file in y_pred_files
            )
    bce_dict = {}
    for alpha, bce in results:
        if alpha is not None and bce is not None:
            bce_dict[alpha] = bce
    print(bce_dict)
    x,y = bce_dict.items()
    plt.plot(x, y, marker = 'x', linestyle = '')
    plt.xlabel('Gromov Weighting')
    plt.ylabel('Binary cross entropy')
    plt.title('BCE vs Gromov Weighting')
    plt.tight_layout()
    plt.savefig(f'BCE_{featurisation}_{method}_{distance}.pdf')

if __name__ == "__main__":
    t_1 = time.time()
    featurisation = 'crys'
    distance = 'euclidean'             # Example distance metric
    method = 'adjacency'                     # Example method
    run_parallel_BCE_calcs(featurisation, distance, method)
    print('Total script time elapsed: {:.2f} seconds'.format(time.time() - t_1))
