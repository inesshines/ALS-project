print("1️ Import des librairies")

import pandas as pd
from utils import extract_audio_features, extract_emg_features
from model import build_model
import numpy as np

print("2️ Chargement des labels")

labels = pd.read_csv("data/labels.csv")
print(labels.head())

print("3️ Extraction des features")

Xa, Xe, y = [], [], []

for _, row in labels.iterrows():
    print("Traitement :", row["id"])
    Xa.append(extract_audio_features(f"data/audio/{row['id']}.wav"))
    Xe.append(extract_emg_features(f"data/emg/{row['id']}.csv"))
    y.append(row["label"])

Xa = np.array(Xa)
Xe = np.array(Xe)
y = np.array(y)

print("4️ Construction du modèle")

model = build_model(Xa.shape[1], Xe.shape[1])
model.summary()

print("5️ Entraînement")

model.fit([Xa, Xe], y, epochs=3, verbose=1)

print(" Fin du programme")
