import streamlit as st
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.hr_model import generate_hr_data, build_kmeans, cluster_summary
import plotly.express as px

st.title("HRInsight - Analyse de l'Attrition RH")

@st.cache_data
def load_data():
    return generate_hr_data()

data = load_data()

st.header("Exploration des données")
fig = px.histogram(data, x='salary', color='left', title='Attrition par niveau de salaire')
st.plotly_chart(fig)

st.header("Clustering")
clustered, model = build_kmeans(data)
summary = cluster_summary(clustered)

st.write(summary)
fig2 = px.scatter(clustered, x='satisfaction_level', y='last_evaluation', color='cluster', title='Clusters d\'employés')
st.plotly_chart(fig2)

st.header("Recommandations")
st.write("Cluster 0 : employés à risque élevé, focus sur la satisfaction et les heures de travail.")