import pandas as pd
import numpy as np
import random

# print(np.nan)
S = pd.Series([random.randint(1, 10) for i in range(4)] + [np.nan])
print(S)

for i in S:
    print(i)

for index, value in enumerate(S):
    print(f"index: {index},\tvalue {value}")
