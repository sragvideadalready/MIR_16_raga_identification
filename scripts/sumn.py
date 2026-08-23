# import numpy as np
# import os
# from pathlib import Path
# npz_path = Path("data\interim/npz_features_temporal\Abhishek_Raghuram.Deva_Shri.npz")
# # npz_path_old= Path("data/interim/npz_features/Abhishek_Raghuram.Deva_Shri.npz")
# # data_old = np.load(npz_path_old, allow_pickle=False)
# data = np.load(npz_path, allow_pickle=False)

# print(data["pitch"][5000:5050])
# # # print(f"Old data files: {data_old.files}")
# # # print(f"New data files: {data.files}")
# for key in data.files:
#     print(f"Key: {key}, Shape: {data[key].shape}")
#     for i in data[key]:
#         print(f"  Subkey: {key}, Shape: {data[key][key].shape}")


import numpy as np
from collections import Counter

data = np.load(
    r"data\processed\temporal_tensors\temporal_gamaka_200sec_with_overlap.npz",
    allow_pickle=True
)

splits = data["splits"]

print("RAW:")
print(splits[:20])

print("\nAS STR:")
splits = splits.astype(str)
print(splits[:20])

print("\nCOUNTS:")
print(Counter(splits))