import streamlit as st

data_explorer = st.Page(
    "pages/1_Data_Explorer.py",
    title="Data Explorer",
    icon="📊",
    default=True
)

statistical_discoveries = st.Page(
    "pages/2_Statistical_Discoveries.py",
    title="Statistical Discoveries",
    icon="📈"
)


credit_score_prediction = st.Page(
    "pages/3_Credit_Score_Prediction.py",
    title="Credit Score Prediction",
    icon = "🔮"
)

default_prediction = st.Page(
    "pages/4_Default_Prediction.py",
    title="Default Prediction",
    icon="🎯"
)

pg = st.navigation([
    data_explorer,
    statistical_discoveries,
    credit_score_prediction,
    default_prediction
])

pg.run()