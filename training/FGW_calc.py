#Imports
import pandas as pd
import numpy as np

import os,sys
sys.path.append(os.path.realpath('/home/matthew/src/ChemFGW/lib'))
from small_FGW_calc import run_FGW
from joblib import Parallel, delayed, cpu_count, dump, load
import tempfile
import pickle
import ot
import argparse
import time

graph_dir = 'seed_graphs/'
featurisation = 'onehot'
alphas = np.linspace(0,1,21)
distance = 'cosine'
method = 'harmonic_distance'
out_dir = f'{featurisation}_results'
run_FGW(alphas, distance, 
        featurisation, 
        method,
        graph_dir=graph_dir,
        out_dir=out_dir)