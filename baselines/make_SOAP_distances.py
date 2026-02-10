from dscribe.descriptors import SOAP
from ase import Atoms
import json
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.core import Structure
import numpy as np
import pandas as pd
with open('make_graphs/Fabini_structures.json','r') as f:
    struc_data = json.load(f)
mpids,struc_dicts = zip(*struc_data.items())
structures = [Structure.from_dict(d) for d in struc_dicts]
ad = AseAtomsAdaptor()
all_atoms = [ad.get_atoms(s) for s in structures]
onehot_df = pd.read_csv('/home/matthew/projects/FGW_for_PVs/make_graphs/all_embeddings/onehot.csv',index_col=0)
soap = SOAP(
    species=list(onehot_df.index),   # should be just elements in dataset
    r_cut=5.0,
    n_max=8,
    l_max=6,
    periodic=True,
    average="inner" 
)

Xsoap = soap.create(all_atoms)  # list of ASE Atoms

# kernel
K = Xsoap @ Xsoap.T

# convert to distance
Dsoap = np.sqrt(
    np.diag(K)[:,None] + np.diag(K)[None,:] - 2*K
)
df = pd.DataFrame(Dsoap,index=mpids,columns=mpids)
df.to_csv('SOAP_distances.csv')
