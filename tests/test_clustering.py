"""
Unit tests for clustering module
"""

import pytest
import numpy as np
import tempfile
import os
from src.clustering import KMeansClustering, GaussianMixtureModel


class TestKMeansClustering:
    """Test K-Means clustering"""
    
    def test_initialize_kmeans(self):
        """Test KMeans initialization"""
        kmeans = KMeansClustering(n_clusters=3)
        assert kmeans.n_clusters == 3
        assert kmeans.labels is None
    
    def test_fit_kmeans(self, sample_data):
        """Test K-Means fitting"""
        kmeans = KMeansClustering(n_clusters=3)
        kmeans.fit(sample_data)
        
        assert kmeans.labels is not None
        assert len(kmeans.labels) == len(sample_data)
        assert len(np.unique(kmeans.labels)) <= 3
    
    def test_predict_kmeans(self, sample_data):
        """Test K-Means prediction"""
        kmeans = KMeansClustering(n_clusters=3)
        kmeans.fit(sample_data)
        
        new_data = np.random.randn(10, sample_data.shape[1])
        predictions = kmeans.predict(new_data)
        
        assert len(predictions) == 10
        assert all(p in range(3) for p in predictions)
    
    def test_get_centers(self, sample_data):
        """Test cluster centers retrieval"""
        kmeans = KMeansClustering(n_clusters=3)
        kmeans.fit(sample_data)
        
        centers = kmeans.get_centers()
        assert centers.shape == (3, sample_data.shape[1])
    
    def test_save_load_kmeans(self, sample_data, temp_model_dir):
        """Test K-Means model persistence"""
        kmeans = KMeansClustering(n_clusters=3)
        kmeans.fit(sample_data)
        
        model_path = os.path.join(temp_model_dir, 'kmeans.pkl')
        kmeans.save(model_path)
        
        kmeans2 = KMeansClustering(n_clusters=3)
        kmeans2.load(model_path)
        
        # Verify loaded model works
        predictions = kmeans2.predict(sample_data[:5])
        assert len(predictions) == 5


class TestGaussianMixture:
    """Test Gaussian Mixture Model"""
    
    def test_initialize_gmm(self):
        """Test GMM initialization"""
        gmm = GaussianMixtureModel(n_components=3)
        assert gmm.n_components == 3
        assert gmm.labels is None
    
    def test_fit_gmm(self, sample_data):
        """Test GMM fitting"""
        gmm = GaussianMixtureModel(n_components=3)
        gmm.fit(sample_data)
        
        assert gmm.labels is not None
        assert len(gmm.labels) == len(sample_data)
        assert gmm.probabilities is not None
    
    def test_predict_proba_gmm(self, sample_data):
        """Test GMM probabilistic predictions"""
        gmm = GaussianMixtureModel(n_components=3)
        gmm.fit(sample_data)
        
        new_data = np.random.randn(5, sample_data.shape[1])
        proba = gmm.predict_proba(new_data)
        
        assert proba.shape == (5, 3)
        assert np.allclose(proba.sum(axis=1), 1.0)  # Probabilities sum to 1
    
    def test_save_load_gmm(self, sample_data, temp_model_dir):
        """Test GMM model persistence"""
        gmm = GaussianMixtureModel(n_components=3)
        gmm.fit(sample_data)
        
        model_path = os.path.join(temp_model_dir, 'gmm.pkl')
        gmm.save(model_path)
        
        gmm2 = GaussianMixtureModel(n_components=3)
        gmm2.load(model_path)
        
        # Verify loaded model works
        predictions = gmm2.predict(sample_data[:5])
        assert len(predictions) == 5
