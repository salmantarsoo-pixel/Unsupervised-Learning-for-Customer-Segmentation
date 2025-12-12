"""
Clustering models and algorithms for customer segmentation
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any
import joblib


class KMeansClustering:
    """K-Means clustering for customer segmentation"""
    
    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        """
        Initialize K-Means clustering
        
        Args:
            n_clusters: Number of clusters
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.labels = None
        self.inertia = None
        
    def fit(self, X: np.ndarray) -> 'KMeansClustering':
        """Fit K-Means model"""
        self.model.fit(X)
        self.labels = self.model.labels_
        self.inertia = self.model.inertia_
        print(f"✓ K-Means fitted with {self.n_clusters} clusters")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels"""
        return self.model.predict(X)
    
    def get_centers(self) -> np.ndarray:
        """Get cluster centers"""
        return self.model.cluster_centers_
    
    def save(self, filepath: str) -> None:
        """Save model"""
        joblib.dump(self.model, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load model"""
        self.model = joblib.load(filepath)
        print(f"✓ Model loaded from {filepath}")


class GaussianMixtureModel:
    """Gaussian Mixture Model for probabilistic clustering"""
    
    def __init__(self, n_components: int = 3, random_state: int = 42):
        """
        Initialize GMM
        
        Args:
            n_components: Number of components
            random_state: Random seed
        """
        self.n_components = n_components
        self.model = GaussianMixture(n_components=n_components, random_state=random_state)
        self.labels = None
        self.probabilities = None
        
    def fit(self, X: np.ndarray) -> 'GaussianMixtureModel':
        """Fit GMM"""
        self.model.fit(X)
        self.labels = self.model.predict(X)
        self.probabilities = self.model.predict_proba(X)
        print(f"✓ GMM fitted with {self.n_components} components")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels"""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions"""
        return self.model.predict_proba(X)
    
    def get_aic(self) -> float:
        """Get AIC score"""
        return self.model.aic(self.model._estimate_weighted_log_gaussian_density(
            self.model.means_, self.model.covariances_, self.model.covariance_type))
    
    def get_bic(self) -> float:
        """Get BIC score"""
        return self.model.bic(self.model._estimate_weighted_log_gaussian_density(
            self.model.means_, self.model.covariances_, self.model.covariance_type))
    
    def save(self, filepath: str) -> None:
        """Save model"""
        joblib.dump(self.model, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load model"""
        self.model = joblib.load(filepath)
        print(f"✓ Model loaded from {filepath}")
