"""
Evaluation metrics for clustering
"""

import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from typing import Dict, Any


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Evaluate clustering quality using multiple metrics
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {}
    
    # Silhouette Score (-1 to 1, higher is better)
    metrics["silhouette"] = silhouette_score(X, labels)
    
    # Davies-Bouldin Index (lower is better)
    metrics["davies_bouldin"] = davies_bouldin_score(X, labels)
    
    # Calinski-Harabasz Index (higher is better)
    metrics["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    
    return metrics


def find_optimal_clusters(X: np.ndarray, k_range: range, metric: str = "silhouette") -> Dict[str, Any]:
    """
    Find optimal number of clusters using elbow method or silhouette score
    
    Args:
        X: Feature matrix
        k_range: Range of k values to test
        metric: Metric to use ('silhouette', 'davies_bouldin', 'calinski_harabasz')
        
    Returns:
        Dictionary with optimal k and scores
    """
    from sklearn.cluster import KMeans
    
    scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        if metric == "silhouette":
            score = silhouette_score(X, labels)
        elif metric == "davies_bouldin":
            score = davies_bouldin_score(X, labels)
        elif metric == "calinski_harabasz":
            score = calinski_harabasz_score(X, labels)
        else:
            score = kmeans.inertia_
        
        scores.append(score)
    
    if metric in ["davies_bouldin"]:
        optimal_k = k_range[np.argmin(scores)]
    else:
        optimal_k = k_range[np.argmax(scores)]
    
    return {
        "optimal_k": optimal_k,
        "scores": scores,
        "k_range": list(k_range),
    }
