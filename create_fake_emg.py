import numpy as np
import pandas as pd
import os

os.makedirs("data/emg", exist_ok=True)

for pid in ["p001", "p002", "p003", "p004"]:
    signal = np.random.normal(0, 1, 1000)
    df = pd.DataFrame(signal, columns=["signal"])
    df.to_csv(f"data/emg/{pid}.csv", index=False)
