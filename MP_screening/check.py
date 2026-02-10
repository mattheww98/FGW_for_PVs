import pandas as pd
import numpy as np
df = pd.read_csv('../make_graphs/all_embeddings/skip.csv',index_col=0)
print(df.max(axis=0))
