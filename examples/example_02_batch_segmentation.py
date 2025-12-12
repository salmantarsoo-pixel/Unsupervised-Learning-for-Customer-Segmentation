"""
Example 2: Batch customer segmentation from CSV
"""

import sys
import os
import pandas as pd
from src.data_loader import DataLoader
from src.clustering import KMeansClustering
from src.evaluation import evaluate_clustering, find_optimal_clusters


def main():
    """Run batch segmentation example"""
    
    # Create sample data CSV for demo
    demo_data = {
        'Annual Income': np.random.uniform(20000, 150000, 100),
        'Spending Score': np.random.uniform(0, 100, 100),
        'Age': np.random.uniform(18, 70, 100),
        'Frequency': np.random.uniform(1, 10, 100),
        'Recency Days': np.random.uniform(0, 365, 100),
    }
    
    import numpy as np
    df = pd.DataFrame(demo_data)
    csv_path = "sample_customers.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Created sample data: {csv_path}")
    
    # Load and preprocess data
    loader = DataLoader(csv_path)
    X = loader.preprocess(scale=True)
    
    # Find optimal clusters
    print("\n=== Finding Optimal Clusters ===")
    results = find_optimal_clusters(X, range(2, 8), metric="silhouette")
    optimal_k = results["optimal_k"]
    print(f"Optimal k: {optimal_k}")
    
    # Perform clustering
    kmeans = KMeansClustering(n_clusters=optimal_k)
    kmeans.fit(X)
    
    # Evaluate
    metrics = evaluate_clustering(X, kmeans.labels)
    print(f"\n=== Evaluation Metrics ===")
    print(f"Silhouette Score: {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz Index: {metrics['calinski_harabasz']:.4f}")
    
    # Assign clusters
    df['Segment'] = kmeans.labels
    print(f"\n=== Segment Distribution ===")
    print(df['Segment'].value_counts().sort_index())
    
    # Save results
    df.to_csv("customers_with_segments.csv", index=False)
    print(f"\n✓ Results saved to customers_with_segments.csv")
    
    # Cleanup
    os.remove(csv_path)


if __name__ == "__main__":
    main()
