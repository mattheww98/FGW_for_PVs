import pandas as pd
import numpy as np

from pymatgen.core import Structure
from jarvis.core.atoms import Atoms as JAtoms
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.io.ase import AseAtomsAdaptor

import os,sys
sys.path.append(os.path.realpath('/home/matthew/src/ChemFGW/lib'))
from graph import Graph
from small_FGW_calc import run_FGW
from ot_distances import Fused_Gromov_Wasserstein_distance
import ot
from ase import Atoms,io
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed, cpu_count, load
import pickle
import json
import time

def geometry_cost(atoms:Atoms):
    cell = atoms.get_cell()
    pbc = [False, True, True]
    s_pos = atoms.get_scaled_positions()
    ds = s_pos[:, None, :] - s_pos[None, :, :]
    for ax in range(3):
        if pbc[ax]:
            ds[:, :, ax] -= np.round(ds[:, :, ax])
    dd = np.tensordot(ds, cell, axes=([2],[0]))
    c = np.linalg.norm(dd, axis=2)
    return c

def convert_single_structure(structure, label, feature_df,C=None):
    g = Graph()
    bv = BVAnalyzer()
    try:
        structure = bv.get_oxi_state_decorated_structure(structure)
    except Exception as e:
        print(f"Warning: failed to get OS - {e}")
    try:
        struct_graph = StructureGraph.from_local_env_strategy(structure, CrystalNN())
    except ValueError as v:
        print(structure)
        print(f"failue: {v} - repeating with 10A search_cutoff")
        struct_graph = StructureGraph.from_local_env_strategy(structure, CrystalNN(search_cutoff=10))

    atom_names = [site.label for site in struct_graph.structure.sites]
    
    if label in ['skip', 'xeno', 'rand', 'mat2', 'crys', 'cgnf','magp','mats','megn','oliy','onehot']:
        node_dict = {i: feature_df.loc[atom_name,:].tolist() for i, atom_name in enumerate(atom_names)}
    else:
        node_dict = {}

    g.add_attributes(node_dict)

    for edge in struct_graph.graph.edges():
        g.add_edge(edge)
    if C is not None:
        g.C = C
    return g


def MP_mat_to_seeds(mpid,struc,seed_dict,embedding,alpha,distance, method,feature_data,force_recompute=False,normalise_C=True):
    start_time = time.time()
    dists = []
    if method is not None:                                                                                                      force_recompute=True
    structure = Structure.from_dict()
    ad = AseAtomsAdaptor()
    C = geometry_cost(ad.get_atoms(structure))
    graph = convert_single_structure(structure, embedding, feature_data,C=C)
    for g in seed_dict.values():
        fgw = Fused_Gromov_Wasserstein_distance(
            alpha=alpha,
            features_metric=distance,
            method=method,
            force_recompute=force_recompute,
            normalise_C = normalise_C
        )
        try:
            fgw_dist = fgw.graph_d(graph, g)
        except Exception:
            fgw_dist = np.nan
        dists.append(fgw_dist)
    print(f"{time.time()-start_time} seconds to complete one MP material")
    return (mpid, dists)

if __name__ == '__main__':
    alpha = 0.1
    embedding = 'oliy'
    distance = 'euclidean'
    method = 'atomic_distance'
    normalise_C = True
    n_cores = cpu_count()-1
    feature_data = pd.read_csv(f'../make_graphs/all_embeddings/{embedding}.csv',index_col=0)
    with open('all_MP_structures.json','r') as f:
        mp_structures = json.load(f)
    with open(f'seed_graphs/graph_{embedding}.pkl','rb') as f:
        seed_dict = pickle.load(f)
    clean_mp_structures = {k:v for k,v in mp_structures.items() if len(v['elements'])>1}
    parallel_results = Parallel(n_jobs=n_cores)(
        delayed(MP_mat_to_seeds)(mpid,mp_struc, embedding, alpha,distance,method,feature_data,normalise_C=normalise_C) for mpid,mp_struc in clean_mp_structures.items())
    seed_mpid_list = list(seed_dict.keys())
    results_dict = {}
    for mpid, dists in parallel_results:
        results_dict[mpid] = {seed_mpid_list[i]: round(dists[i],6) for i in range(len(seed_mpid_list))}
    out_df = pd.DataFrame.from_dict(results_dict,orient='index')
    out_df.to_csv(f'FGW_MP_to_seeds_{embedding}_{distance}_{method}_alpha_{alpha}.csv')
    
