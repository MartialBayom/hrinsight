import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from typing import Tuple


def generate_hr_data(n=200):
    data = pd.DataFrame({
        'satisfaction_level': np.random.rand(n),
        'last_evaluation': np.random.rand(n),
        'number_project': np.random.randint(2, 7, n),
        'average_montly_hours': np.random.randint(90, 320, n),
        'time_spend_company': np.random.randint(1, 11, n),
        'work_accident': np.random.choice([0,1], n),
        'promotion_last_5years': np.random.choice([0,1], n, p=[0.9,0.1]),
        'salary': np.random.choice(['low','medium','high'], n, p=[0.4,0.4,0.2]),
        'left': np.random.choice([0,1], n, p=[0.75,0.25])
    })
    return data


def build_kmeans(data: pd.DataFrame, n_clusters: int = 3):
    encoded = pd.get_dummies(data[['salary']])
    features = pd.concat([data[['satisfaction_level','last_evaluation','number_project','average_montly_hours','time_spend_company']], encoded], axis=1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(features)
    data['cluster'] = labels
    return data, kmeans


def cluster_summary(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby('cluster').agg({
        'satisfaction_level': 'mean',
        'last_evaluation': 'mean',
        'left': 'mean',
        'average_montly_hours': 'mean'
    }).reset_index()