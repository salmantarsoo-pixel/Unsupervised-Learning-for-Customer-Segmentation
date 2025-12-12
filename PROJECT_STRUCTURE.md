# Project Structure Documentation

This document provides a detailed overview of the project structure and file organization.

## Directory Tree

```
customer-segmentation/
│
├── src/                              # Source code package
│   ├── __init__.py                   # Package initialization with exports
│   ├── data_loader.py               # Data loading and preprocessing
│   ├── clustering.py                # Clustering models (K-Means, GMM)
│   ├── evaluation.py                # Clustering evaluation metrics
│   └── inference.py                 # Production inference engine
│
├── data/                            # Data directory
│   ├── raw/                         # Original raw data
│   └── processed/                   # Cleaned and scaled data
│
├── notebooks/                       # Jupyter notebooks
│   └── Unsupervised_Machine_Learning_Customer_Segmentation_Project.ipynb
│
├── examples/                        # Example scripts
│   ├── __init__.py                  # Package initialization
│   ├── example_01_basic_inference.py
│   └── example_02_batch_segmentation.py
│
├── tests/                           # Unit tests
│   ├── __init__.py                  # Package initialization
│   ├── conftest.py                  # Pytest fixtures and configuration
│   ├── test_data_loader.py          # Tests for data loading module
│   ├── test_clustering.py           # Tests for clustering module
│   └── test_inference.py            # Tests for inference module
│
├── models/                          # Trained models and artifacts
│   ├── kmeans_model.pkl             # K-Means model
│   ├── gmm_model.pkl                # Gaussian Mixture Model
│   └── scaler.pkl                   # StandardScaler for preprocessing
│
├── setup.py                         # Package configuration
├── requirements.txt                 # Project dependencies
├── README.md                        # Main documentation
├── MODEL_CARD.md                    # Model specifications
├── CONTRIBUTING.md                  # Contribution guidelines
├── PROJECT_STRUCTURE.md             # This file
├── LICENSE                          # MIT License
└── .gitignore                       # Git exclusions
```

## Module Descriptions

### 1. src/ (Source Code Package)

#### `data_loader.py`
**Purpose**: Load and preprocess customer data

**Key Classes**:
- `DataLoader`: Main class for data loading and preprocessing

**Key Methods**:
- `load_data()`: Load CSV file
- `preprocess()`: Apply scaling and feature selection
- `get_statistics()`: Compute data statistics
- `save_scaler()`: Persist scaler for production
- `load_scaler()`: Load pre-trained scaler
- `inverse_transform()`: Reverse scaling

**Usage Example**:
```python
from src.data_loader import DataLoader

loader = DataLoader('data/raw/customers.csv')
X = loader.preprocess(drop_columns=['CustomerID'], scale=True)
loader.save_scaler('models/scaler.pkl')
```

#### `clustering.py`
**Purpose**: Implement clustering algorithms

**Key Classes**:
- `KMeansClustering`: K-Means clustering wrapper
- `GaussianMixtureModel`: GMM clustering wrapper

**Key Methods**:
- `fit()`: Train model
- `predict()`: Assign labels
- `get_centers()/get_aic()/get_bic()`: Model inspection
- `save()/load()`: Model persistence

**Usage Example**:
```python
from src.clustering import KMeansClustering

kmeans = KMeansClustering(n_clusters=4)
kmeans.fit(X_train)
labels = kmeans.predict(X_test)
kmeans.save('models/kmeans_model.pkl')
```

#### `evaluation.py`
**Purpose**: Evaluate clustering quality

**Key Functions**:
- `evaluate_clustering()`: Compute all metrics
- `find_optimal_clusters()`: Elbow method analysis

**Metrics**:
- Silhouette Score: Cluster cohesion and separation
- Davies-Bouldin Index: Average cluster similarity
- Calinski-Harabasz Index: Between/within cluster variance

**Usage Example**:
```python
from src.evaluation import evaluate_clustering, find_optimal_clusters

metrics = evaluate_clustering(X, labels)
results = find_optimal_clusters(X, range(2, 10), metric='silhouette')
```

#### `inference.py`
**Purpose**: Production-ready segmentation engine

**Key Classes**:
- `SegmentationInference`: Inference wrapper with preprocessing

**Key Methods**:
- `predict()`: Single sample prediction
- `predict_batch()`: Batch predictions
- `get_segment_sizes()`: Segment distribution
- `get_segment_profiles()`: Mean features per segment
- `set_cluster_names()`: Human-readable names

**Usage Example**:
```python
from src.inference import SegmentationInference

inference = SegmentationInference('models/kmeans.pkl', 'models/scaler.pkl')
result = inference.predict(customer_features)
```

### 2. data/ (Data Directory)

**Purpose**: Store customer data files

**Structure**:
```
data/
├── raw/              # Original unprocessed data
└── processed/        # Cleaned and scaled data
```

**Expected Data Format**: CSV with numerical features

### 3. notebooks/ (Jupyter Notebooks)

**Purpose**: Interactive exploration and analysis

**Contains**:
- Original analysis notebook from Colab
- Can be used for EDA, visualization, experimentation

**Usage**:
```bash
jupyter notebook notebooks/
```

### 4. examples/ (Example Scripts)

**Purpose**: Demonstrate library usage

#### `example_01_basic_inference.py`
- Shows basic K-Means clustering
- Creates synthetic data
- Evaluates with metrics
- Displays results

**Run**: `python examples/example_01_basic_inference.py`

#### `example_02_batch_segmentation.py`
- Loads CSV data
- Finds optimal cluster count
- Performs clustering
- Saves results with segment assignments

**Run**: `python examples/example_02_batch_segmentation.py`

### 5. tests/ (Unit Tests)

**Purpose**: Ensure code reliability

**Test Files**:

#### `conftest.py`
- Pytest configuration
- Shared fixtures (sample_data, temp_model_dir)

#### `test_data_loader.py`
- Tests for DataLoader class
- Data loading, preprocessing, scaling
- Scaler persistence
- Statistics computation

#### `test_clustering.py`
- Tests for KMeans and GMM
- Model fitting, prediction
- Cluster centers, probabilities
- Model serialization

#### `test_inference.py`
- Tests for SegmentationInference
- Single and batch predictions
- Segment profiling
- Preprocessing

**Run Tests**:
```bash
pytest tests/ -v                    # All tests
pytest tests/test_clustering.py -v  # Specific file
pytest tests/ --cov=src             # With coverage
```

### 6. models/ (Model Artifacts)

**Purpose**: Store trained models

**Expected Files**:
- `kmeans_model.pkl`: Serialized K-Means model
- `gmm_model.pkl`: Serialized GMM model
- `scaler.pkl`: StandardScaler for preprocessing

**Creation**:
```python
kmeans.save('models/kmeans_model.pkl')
loader.save_scaler('models/scaler.pkl')
```

## Configuration Files

### `setup.py`
```python
# Package metadata and installation configuration
# Enables: pip install -e .

setup(
    name="customer-segmentation-ml",
    version="1.0.0",
    author="Salman Tarsoo",
    packages=find_packages(),
    install_requires=[...],
)
```

### `requirements.txt`
```
# All project dependencies
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
# ... (see full file for all)
```

### `.gitignore`
```
# Excludes from version control
# Python cache, virtualenvs, IDE files
# Data and model files
# OS files
```

### `.gitattributes`
```
# Controls language detection on GitHub
# Forces Python language detection
# Marks notebooks as documentation
```

## Data Flow

```
Raw Data (CSV)
     ↓
DataLoader.load_data()
     ↓
DataLoader.preprocess()
     ↓
Scaled Features
     ↓
KMeansClustering.fit()
     ↓
Trained Model + Scaler
     ↓
SegmentationInference
     ↓
Customer Segments
```

## Common Tasks

### Task 1: Train a Model
```bash
# Python script
python -c "
from src.data_loader import DataLoader
from src.clustering import KMeansClustering
from src.evaluation import evaluate_clustering

loader = DataLoader('data/raw/customers.csv')
X = loader.preprocess(scale=True)

kmeans = KMeansClustering(n_clusters=4)
kmeans.fit(X)

metrics = evaluate_clustering(X, kmeans.labels)
print(metrics)

kmeans.save('models/kmeans_model.pkl')
loader.save_scaler('models/scaler.pkl')
"
```

### Task 2: Run Tests
```bash
pytest tests/ -v --cov=src
```

### Task 3: Run Example
```bash
python examples/example_01_basic_inference.py
```

### Task 4: Load Pre-trained Model
```python
from src.inference import SegmentationInference

inference = SegmentationInference(
    'models/kmeans_model.pkl',
    'models/scaler.pkl'
)
result = inference.predict(new_customer_features)
```

## Dependencies Between Modules

```
inference.py
    ↑
    └── depends on: clustering.py, data_loader.py

clustering.py
    ↑
    └── depends on: sklearn (KMeans, GMM)

evaluation.py
    ↑
    └── depends on: sklearn (metrics)

data_loader.py
    ↑
    └── depends on: sklearn (StandardScaler), pandas, numpy
```

## Best Practices

### 1. Data Management
- Keep raw data in `data/raw/`
- Save processed data in `data/processed/`
- Include data loading in version control (if small)
- Use `.gitignore` for large files

### 2. Model Management
- Version models with timestamps
- Keep scaler with model
- Document preprocessing steps
- Use joblib for serialization

### 3. Code Organization
- One class per file (if complex)
- Group related functions together
- Use clear module names
- Document with docstrings

### 4. Testing
- Test each module separately
- Use fixtures for reusable data
- Aim for > 85% coverage
- Test edge cases

### 5. Documentation
- Update docstrings when changing code
- Keep README in sync
- Document assumptions
- Provide examples

## Version Control

### File Structure in Git
```
.git/
├── objects/
├── refs/
└── HEAD

Tracked files:
- src/
- tests/
- examples/
- notebooks/
- *.md, *.py, *.txt (config files)

Ignored files:
- __pycache__/
- *.pkl (models)
- data/raw/
- data/processed/
- .ipynb_checkpoints/
```

## Future Extensions

### Potential Additions
1. **DBSCAN Clustering**: For arbitrary cluster shapes
2. **Hierarchical Clustering**: For dendrograms
3. **PCA/UMAP**: Dimensionality reduction
4. **API Server**: Flask/FastAPI for predictions
5. **Dashboard**: Streamlit visualization
6. **Advanced Metrics**: Additional evaluation metrics
7. **Logging**: Comprehensive logging system

## File Manifest

**Total Files**: ~25
- Source code: 5 files
- Tests: 5 files
- Examples: 2 files
- Documentation: 6 files
- Configuration: 6 files
- Data/Models: 2 directories

---

**Document Version**: 1.0.0
**Last Updated**: 2024
