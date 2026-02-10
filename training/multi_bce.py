import pandas as pd
import numpy as np
from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import gc
import os
from functools import partial
import time
import json

class MultiBCEProcessor:
    def __init__(
            self, 
            featurisations=['rand'],
            distances=['euclidean'], 
            alphas=np.linspace(0,1,3), 
            base_dir=os.getcwd(), 
            training_set_size=10, 
            n_random_subsets=3
        ):
        self.base_dir = base_dir
        self.training_set_size = training_set_size
        self.n_random_subsets = n_random_subsets

        self.seed_dict = {0:0, 1:42, 2:123}

        self.featurisations = featurisations
        self.distances = distances
        self.alphas = alphas

        param_combinations = list(product(self.featurisations, self.distances, self.alphas))
        if self.training_set_size == 4346:
            self.all_jobs = [
                (featurisation, distance, alpha, 0)
                for featurisation, distance, alpha in param_combinations
            ]
            subset_range = [0]
        else:
            self.all_jobs = [
                (*params, subset_idx) 
                for params in param_combinations
                for subset_idx in range(n_random_subsets)
            ]
            subset_range = range(n_random_subsets)

        self.slme = {}
        for subset_idx in subset_range:
            if self.training_set_size == 4346:
                path = os.path.join(self.base_dir,'slme','train_full.csv')
            else:
                path = os.path.join(self.base_dir, 'slme', f"train_random_{self.training_set_size}_{self.seed_dict[subset_idx]}.csv")
            self.slme[subset_idx] = pd.read_csv(path, index_col = 0).to_numpy()

        print(f"Initialized with {len(self.all_jobs)} jobs ({len(param_combinations)} param combos x {n_random_subsets} subsets)")
        print(f"Preloaded {len(self.slme)} SLME subset into memory")    
    
    
    def load_fgw_subset(self, featurisation, distance, alpha, subset_idx):
        """Load precomputed FGW subset for given parameters."""
        if self.training_set_size == 4346:
            path = os.path.join(
                self.base_dir,featurisation,distance,f"{featurisation}FGW_{alpha:.2f}_{distance}.csv"
            )
            data = pd.read_csv(path,index_col=0)
            with open('train_list.json','r') as file:
               train_list = json.load(file)
            train_indices = [list(data.columns).index(i) for i in train_list]
            return data.iloc[train_indices,train_indices].to_numpy()
            
        else:
            path = os.path.join(
                self.base_dir, featurisation, distance, str(self.training_set_size),
                str(subset_idx), f"train_random_{alpha:.2f}.csv"
            )
            return pd.read_csv(path, index_col=0).to_numpy()

    def binary_cross_entropy(self, y_true, y_pred, eps=1e-15):
        # Min-max normalization
        y_pred = (y_pred - np.min(y_pred)) / (np.max(y_pred) - np.min(y_pred))  
        y_true = (y_true - np.min(y_true)) / (np.max(y_true) - np.min(y_true))  
        # Clip to avoid log(0)
        y_pred = np.clip(y_pred, eps, 1-eps)
        y_true = np.clip(y_true, eps, 1-eps)
        n = y_true.size
        bce = np.sum(-(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))) # Broadcast calc over full arrays rather than flattening
        return bce / n
    
    def process_single_subset_job(self, job_params):
        featurisation, distance, alpha, subset_idx = job_params
        seed_dict = self.seed_dict
        job_start = time.time()
        try:
            # load subsets
            slme_subset = self.slme[subset_idx]
            fgw_subset = self.load_fgw_subset(featurisation, distance, alpha, subset_idx)

            bce_loss = self.binary_cross_entropy(slme_subset, fgw_subset)

            total_time = time.time() - job_start
            result = {
                'training_size': self.training_set_size,
                'random_seed': seed_dict[subset_idx],
                'featurisation': featurisation,
                'distance': distance,
                'alpha': alpha,
                'bce_loss': bce_loss,
                'total_time': total_time,
            }


            
            # Optional: print progress for long-running jobs
            #if subset_idx == 0:  # Only print for first subset of each file
            #    print(f"{featurisation,distance,subset_idx}: BCE={bce_loss:.6f}, time={total_time:.2f}s")
            
        except Exception as e:
            print(f"Error processing{featurisation,distance}, subset {subset_idx}: {e}")
            result = {
                'featurisation': featurisation,
                'distance': distance,
                'alpha': alpha,
                'subset_idx': subset_idx,
                'training_size': self.training_set_size,
                'bce_loss': np.nan,
                'error': str(e)
            }
        finally:
            # Clean up (less critical with smaller files)
            if 'fgw_df' in locals():
                del fgw_df
            if 'subset_df' in locals():
                del subset_df
            gc.collect()
            
        return result
    
    def process_all_jobs(self, n_processes=24):
        print(f" Starting SUBSET-LEVEL processing with {n_processes} processes")
        print(f"Total individual jobs: {len(self.all_jobs)}")
        print(f"Jobs per process: {len(self.all_jobs) / n_processes:.1f}")
        print(f"Estimated peak RAM: {n_processes * 1.2:.1f}GB") #change to depend on training set size
        
        start_time = time.time()
        
        # Use ProcessPoolExecutor for better job distribution with many small jobs
        with ProcessPoolExecutor(max_workers=n_processes) as executor:
            # Submit all jobs
            future_to_job = {
                executor.submit(self.process_single_subset_job, job): job 
                for job in self.all_jobs
            }
            
            # Collect results with progress tracking
            results = []
            completed = 0
            for future in as_completed(future_to_job):
                result = future.result()
                results.append(result)
                completed += 1
                
                # Progress update every 50 jobs
                if completed % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed * 60  # jobs per minute
                    eta = (len(self.all_jobs) - completed) / (rate / 60)
                    print(f"Progress: {completed}/{len(self.all_jobs)} ({completed/len(self.all_jobs)*100:.1f}%) "
                          f"- {rate:.1f} jobs/min - ETA: {eta/60:.1f}min")
        
        total_time = time.time() - start_time
        results_df = pd.DataFrame(results)
        
        print(f" SUBSET-LEVEL processing complete!")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Average time per job: {total_time/len(self.all_jobs):.2f} seconds")
        print(f"Jobs per minute: {len(self.all_jobs)/(total_time/60):.1f}")
        print(f"Results: {len(results_df)} rows")
        print(f"Successful calculations: {(~results_df['bce_loss'].isna()).sum()}")
        
        return results_df
