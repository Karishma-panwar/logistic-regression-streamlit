# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import streamlit as st
st.title("Diabetes Prediction App")
import numpy as np
import pickle
import streamlit as st
import warnings

warnings.filterwarnings("ignore")

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Title
st.title("Diabetes Prediction App")

# User input function
def user_input_parameters():
    pregnancies = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0, 200)
    blood_pressure = st.number_input("Blood Pressure", 0, 150)
    skin_thickness = st.number_input("Skin Thickness", 0, 100)
    insulin = st.number_input("Insulin", 0, 900)
    bmi = st.number_input("BMI", 0.0, 70.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5)
    age = st.number_input("Age", 0, 120)

    data = np.array([[pregnancies, glucose, blood_pressure,
                      skin_thickness, insulin, bmi, dpf, age]])
    return data

# Get input data
input_data = user_input_parameters()

# Prediction
if st.button("Predict"):
    input_scaled = scaler.transform(input_data)
    pred = model.predict(input_scaled)

    if pred[0] == 1:
        st.error("Diabetic")
    else:
        st.success("Not Diabetic")