import streamlit as st
import pandas as pd
import pickle


# Load files


with open(
    "models/scaler.pkl",
    "rb"
) as f:
    scaler = pickle.load(f)



with open(
    "models/pca.pkl",
    "rb"
) as f:
    pca = pickle.load(f)



with open(
    "models/model.pkl",
    "rb"
) as f:
    model = pickle.load(f)



st.title(
    "Breast Cancer Prediction using PCA"
)



# Inputs


radius = st.number_input(
    "Radius Mean",
    value=15.0
)


texture = st.number_input(
    "Texture Mean",
    value=20.0
)


area = st.number_input(
    "Area Mean",
    value=600.0
)


smoothness = st.number_input(
    "Smoothness Mean",
    value=0.1
)



# Remaining columns default values

data = pd.DataFrame(
    {
"radius_mean":[radius],
"texture_mean":[texture],
"perimeter_mean":[90],
"area_mean":[area],
"smoothness_mean":[smoothness],
"compactness_mean":[0.2],
"concavity_mean":[0.2],
"concave points_mean":[0.1],
"symmetry_mean":[0.2],
"fractal_dimension_mean":[0.06],

"radius_se":[0.5],
"texture_se":[1.0],
"perimeter_se":[3],
"area_se":[40],
"smoothness_se":[0.005],
"compactness_se":[0.02],
"concavity_se":[0.03],
"concave points_se":[0.01],
"symmetry_se":[0.02],
"fractal_dimension_se":[0.003],

"radius_worst":[20],
"texture_worst":[25],
"perimeter_worst":[120],
"area_worst":[800],
"smoothness_worst":[0.15],
"compactness_worst":[0.3],
"concavity_worst":[0.3],
"concave points_worst":[0.15],
"symmetry_worst":[0.3],
"fractal_dimension_worst":[0.08]
}
)


# same feature engineering


data["mean_area_ratio"] = (
    data["area_mean"] /
    data["radius_mean"]
)


data["texture_smoothness"] = (
    data["texture_mean"]
    *
    data["smoothness_mean"]
)



if st.button(
    "Predict"
):


    scaled = scaler.transform(
        data
    )


    reduced = pca.transform(
        scaled
    )


    prediction = model.predict(
        reduced
    )


    if prediction[0] == 1:

        st.error(
            "Malignant Tumor"
        )


    else:

        st.success(
            "Benign Tumor"
        )