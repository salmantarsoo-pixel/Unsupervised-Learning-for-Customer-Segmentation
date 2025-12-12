"""
Example 1: Basic customer segmentation with K-Means
"""

import numpy as np
from src.data_loader import DataLoader
from src.clustering import KMeansClustering
from src.evaluation import evaluate_clustering


def main():
    """Run basic segmentation example"""
    
    # Sample data (replace with actual data)
    np.random.seed(42)
    X = np.random.randn(300, 5)
    
    # Initialize data loader
    loader = DataLoader()
    loader.X = X
    loader.feature_names = [f"Feature {i+1}" for i in range(5)]
    
    # Perform K-Means clustering
    kmeans = KMeansClustering(n_clusters=3)
    kmeans.fit(X)
    
    # Evaluate clustering
    metrics = evaluate_clustering(X, kmeans.labels)
    
    print("\n=== Clustering Results ===")
    print(f"Silhouette Score: {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz Index: {metrics['calinski_harabasz']:.4f}")
    print(f"\nCluster Centers:\n{kmeans.get_centers()}")
    print(f"\nCluster Distribution:")
    unique, counts = np.unique(kmeans.labels, return_counts=True)
    for c, count in zip(unique, counts):
        print(f"  Cluster {c}: {count} samples")


if __name__ == "__main__":
    main()
