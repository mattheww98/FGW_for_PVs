import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

def calc_BCEs(feat, distance,method):
    alphas = np.linspace(0,1,21)
    slme_df = pd.read_csv('Fabini_SLME_distances.csv', index_col=0)
    slme_arr = slme_df.to_numpy()
    bces = []
    for alpha in alphas:
        filename = f"../{feat}_results/FGW_results_{feat}_{alpha:.2f}_{method}_{distance}.csv"
        df = pd.read_csv(filename, index_col=0)
        subset_df = df.loc[slme_df.index, slme_df.index]
        arr = subset_df.to_numpy()
        valid_mask = ~(np.isnan(arr))
        y_pred_valid = arr[valid_mask]
        y_true_valid = slme_arr[valid_mask]

        eps=1e-15
        y_pred_valid = (y_pred_valid - np.min(y_pred_valid)) / (np.max(y_pred_valid) - np.min(y_pred_valid))
        y_true_valid = (y_true_valid - np.min(y_true_valid)) / (np.max(y_true_valid) - np.min(y_true_valid))

        # Clip to avoid log(0)
        y_pred_valid = np.clip(y_pred_valid, eps, 1-eps)
        y_true_valid = np.clip(y_true_valid, eps, 1-eps)

        # Calculate BCE only on valid values
        n = y_true_valid.size
        bce = np.sum(-(y_true_valid * np.log(y_pred_valid) + (1 - y_true_valid) * np.log(1 - y_pred_valid)))
        bces.append(bce/n)
    print(alphas,bces)
    plt.plot(alphas, bces, marker = 'x', linestyle = '')
    plt.xlabel('Gromov Weighting')
    plt.ylabel('Binary cross entropy')
    plt.title('BCE vs Gromov Weighting')
    plt.tight_layout()
    plt.savefig(f'BCE_{feat}_{method}_{distance}.pdf')
    bce_dict = {a:b for a,b in zip(alphas,bces)}
    with open(f'BCE_{feat}_{method}_{distance}.json','w+') as f:
        json.dump(bce_dict,f)
if __name__ == "__main__":
    feats = ['crys','rand','skip','onehot','oliy','magp']
    distances = ['euclidean','cosine','cityblock']          
    methods = ['adjacency','harmonic_distance','distance_weighted_harmonic','atomic_distance','distance_weighted_adjacency']
    for method in methods:
        for distance in distances:
            for feat in feats:                    
                calc_BCEs(feat, distance, method)
 
