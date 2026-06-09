import pandas as pd
import pickle
import os

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


os.makedirs(
    "models",
    exist_ok=True
)


# ==========================
# Load dataset
# ==========================

df = pd.read_csv(
    "dataset/breast_cancer.csv"
)


print(df.head())


# ==========================
# Remove unnecessary columns
# ==========================


df.drop(
    [
        "id",
        "Unnamed: 32"
    ],
    axis=1,
    inplace=True
)


# ==========================
# Encoding
# ==========================


encoder = LabelEncoder()


df["diagnosis"] = encoder.fit_transform(
    df["diagnosis"]
)



# ==========================
# Feature Engineering
# ==========================


df["mean_area_ratio"] = (
    df["area_mean"] /
    df["radius_mean"]
)


df["texture_smoothness"] = (
    df["texture_mean"]
    *
    df["smoothness_mean"]
)



# ==========================
# Split Features
# ==========================


X = df.drop(
    "diagnosis",
    axis=1
)


y = df[
    "diagnosis"
]



# ==========================
# Scaling
# ==========================


scaler = StandardScaler()


X_scaled = scaler.fit_transform(
    X
)



# ==========================
# PCA
# ==========================


pca = PCA(
    n_components=5
)


X_pca = pca.fit_transform(
    X_scaled
)



print(
    "PCA shape:",
    X_pca.shape
)



# ==========================
# Train Model
# ==========================


model = LogisticRegression()


model.fit(
    X_pca,
    y
)



# ==========================
# Save files
# ==========================


with open(
    "models/scaler.pkl",
    "wb"
) as f:

    pickle.dump(
        scaler,
        f
    )


with open(
    "models/pca.pkl",
    "wb"
) as f:

    pickle.dump(
        pca,
        f
    )


with open(
    "models/model.pkl",
    "wb"
) as f:

    pickle.dump(
        model,
        f
    )



print(
    "Training completed successfully"
)