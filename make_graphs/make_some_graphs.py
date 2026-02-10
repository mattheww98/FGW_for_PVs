import pandas as pd
import numpy as np

from pymatgen.core import Structure
from jarvis.core.atoms import Atoms as JAtoms
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.io.ase import AseAtomsAdaptor

import os,sys
sys.path.append(os.path.realpath('/home/matthew/src/FGW/lib'))
from graph import Graph
from make_graphs import make_graphs
from ot_distances import Fused_Gromov_Wasserstein_distance
import ot
from ase import Atoms
from ase import io
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed, cpu_count
import pickle
import json
import time

struc_file = 'seed_structures.json'
embeddings = ['magp','onehot']
n_jobs = None
for embedding in embeddings:
    make_graphs(struc_file, embedding,n_jobs,output_folder='seed_graphs')
