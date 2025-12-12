# Getting Started with Customer Segmentation

Quick start guide for using the customer segmentation project.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/salmantarsoo-pixel/customer-segmentation.git
cd customer-segmentation
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Package in Development Mode
```bash
pip install -e .
```

## Quick Start (5 minutes)

### Example 1: Basic Clustering
```python
import numpy as np
from src.data_loader import DataLoader
from src.clustering import KMeansClustering
from src.evaluation import evaluate_clustering

# Create sample data
np.random.seed(42)
X = np.random.randn(100, 5)

# Perform clustering
kmeans = KMeansClustering(n_clusters=3)
kmeans.fit(X)

# Evaluate results
metrics = evaluate_clustering(X, kmeans.labels)
print(f"Silhouette Score: {metrics['silhouette']:.4f}")
print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}")
print(f"Calinski-Harabasz Index: {metrics['calinski_harabasz']:.4f}")
```

### Example 2: Load Your Data
```python
from src.data_loader import DataLoader
from src.clustering import KMeansClustering

# Load CSV file
loader = DataLoader('path/to/your/data.csv')
X = loader.preprocess(
    drop_columns=['CustomerID', 'Name'],  # Remove non-numeric
    scale=True  # Standardize features
)

# Cluster
kmeans = KMeansClustering(n_clusters=4)
kmeans.fit(X)

# Save for later
kmeans.save('models/kmeans_model.pkl')
loader.save_scaler('models/scaler.pkl')

print(f"Clusters: {len(np.unique(kmeans.labels))}")
```

### Example 3: Production Inference
```python
from src.inference import SegmentationInference

# Load trained model and scaler
inference = SegmentationInference(
    'models/kmeans_model.pkl',
    'models/scaler.pkl'
)

# (Optional) Set readable segment names
inference.set_cluster_names({
    0: 'High Value Customers',
    1: 'Regular Customers',
    2: 'At-Risk Customers',
    3: 'Inactive Customers'
})

# Make predictions
customer_features = [50000, 75, 120, 8, 30]  # [income, age, spending, freq, recency]
result = inference.predict(customer_features)

print(f"Segment: {result['cluster_name']}")
print(f"Cluster ID: {result['cluster']}")
```

## Running Examples

```bash
# Example 1: Basic inference
python examples/example_01_basic_inference.py

# Example 2: Batch segmentation
python examples/example_02_batch_segmentation.py
```

## Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_clustering.py -v

# With coverage report
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

## Your Data Format

Prepare your data as CSV with numerical features:

```csv
Annual_Income,Spending_Score,Age,Purchase_Frequency,Recency_Days
45000,75,35,8,30
52000,68,42,6,15
38000,82,28,10,5
...
```

**Important**: 
- All columns must be numerical
- Remove ID columns before preprocessing
- Missing values will be automatically removed
- Features are automatically scaled

## Finding Optimal Number of Clusters

```python
from src.evaluation import find_optimal_clusters

# Test different cluster counts
results = find_optimal_clusters(X, range(2, 11), metric='silhouette')

print(f"Optimal clusters: {results['optimal_k']}")
print(f"Scores: {results['scores']}")

# Train with optimal k
kmeans = KMeansClustering(n_clusters=results['optimal_k'])
kmeans.fit(X)
```

## Evaluating Cluster Quality

```python
from src.evaluation import evaluate_clustering

metrics = evaluate_clustering(X, labels)

print(f"Silhouette Score: {metrics['silhouette']:.4f}")
# Range: -1 to 1 (higher is better)
# > 0.5 is considered good

print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}")
# Range: 0 to infinity (lower is better)
# < 2.0 is considered good

print(f"Calinski-Harabasz Index: {metrics['calinski_harabasz']:.4f}")
# Range: 0 to infinity (higher is better)
# > 100 indicates strong clustering
```

## Gaussian Mixture Models (Alternative)

```python
from src.clustering import GaussianMixtureModel

# GMM provides probabilistic cluster assignments
gmm = GaussianMixtureModel(n_components=3)
gmm.fit(X)

# Get soft assignments (probabilities)
probabilities = gmm.predict_proba(X[:5])
print(probabilities)  # Shape: (5, 3), rows sum to 1

# Hard assignments
labels = gmm.predict(X)
```

## Analyzing Segment Characteristics

```python
# Get segment profiles (mean feature values)
profiles = inference.get_segment_profiles(X_original, labels, feature_names)

# Print profiles
for segment, features in profiles.items():
    print(f"\nSegment {segment}:")
    for feature, value in features.items():
        print(f"  {feature}: {value:.2f}")

# Get segment sizes
segment_sizes = inference.get_segment_sizes(X)
for segment, size in segment_sizes.items():
    pct = (size / len(X)) * 100
    print(f"Segment {segment}: {size} customers ({pct:.1f}%)")
```

## Common Issues

### Import Error: "No module named 'src'"
**Solution**: Install package in development mode
```bash
pip install -e .
```

### Memory Error on Large Dataset
**Solution**: Use mini-batch K-Means or reduce features
```python
# Reduce features with PCA first
from sklearn.decomposition import PCA

pca = PCA(n_components=10)
X_reduced = pca.fit_transform(X)
```

### Poor Cluster Quality
**Solution**: Try different k values or check feature engineering
```python
# Find optimal k
results = find_optimal_clusters(X, range(2, 20), metric='silhouette')

# Try GMM instead of K-Means
gmm = GaussianMixtureModel(n_components=optimal_k)
gmm.fit(X)
```

## Next Steps

1. **Explore Data**: Use Jupyter notebook for EDA
2. **Experiment**: Try different k values
3. **Evaluate**: Use multiple metrics
4. **Deploy**: Save model and scaler
5. **Integrate**: Use inference engine in application

## Resources

- **Documentation**: See `README.md`
- **Model Specs**: See `MODEL_CARD.md`
- **Contributing**: See `CONTRIBUTING.md`
- **Project Structure**: See `PROJECT_STRUCTURE.md`

## Getting Help

- **Issues**: https://github.com/salmantarsoo-pixel/customer-segmentation/issues
- **Email**: salman.tarsoo@gmail.com
- **Discussions**: https://github.com/salmantarsoo-pixel/customer-segmentation/discussions

## Tips for Success

✅ **Do**:
- Standardize/scale your features
- Try multiple k values
- Evaluate with multiple metrics
- Document your experiments
- Test on holdout data

❌ **Don't**:
- Use non-numerical features without encoding
- Skip preprocessing/scaling
- Trust a single metric
- Deploy without testing
- Use on sensitive data without caution

---

**Happy Clustering! 🎯**
