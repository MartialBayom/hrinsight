from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.hr_model import generate_hr_data, build_kmeans, cluster_summary

app = FastAPI(title="HRInsight API")

class ClusterRequest(BaseModel):
    n_clusters: int = 3

@app.get("/")
def root():
    return {"message": "HRInsight API"}

@app.post("/cluster")
def cluster(request: ClusterRequest):
    data = generate_hr_data()
    clustered, _ = build_kmeans(data, request.n_clusters)
    summary = cluster_summary(clustered)
    return summary.to_dict('records')