"""
Unit tests for inference module
"""

import pytest
import numpy as np
import tempfile
import os
import joblib
from src.inference import SegmentationInference
from src.clustering import KMeansClustering
from src.data_loader import DataLoader


class TestSegmentationInference:
    """Test production inference engine"""
    
    @pytest.fixture
    def trained_models(self, sample_data, temp_model_dir):
        """Create and train models for testing"""
        # Train K-Means
        kmeans = KMeansClustering(n_clusters=3)
        kmeans.fit(sample_data)
        model_path = os.path.join(temp_model_dir, 'kmeans.pkl')
        kmeans.save(model_path)
        
        # Create scaler
        loader = DataLoader()
        loader.X = sample_data
        loader.preprocess(scale=True)
        scaler_path = os.path.join(temp_model_dir, 'scaler.pkl')
        loader.save_scaler(scaler_path)
        
        return model_path, scaler_path
    
    def test_initialize_inference(self, trained_models):
        """Test inference engine initialization"""
        model_path, scaler_path = trained_models
        
        inference = SegmentationInference(model_path, scaler_path)
        assert inference.model is not None
        assert inference.scaler is not None
    
    def test_set_cluster_names(self, trained_models):
        """Test setting cluster names"""
        model_path, scaler_path = trained_models
        inference = SegmentationInference(model_path, scaler_path)
        
        names = {0: 'High Value', 1: 'Regular', 2: 'At Risk'}
        inference.set_cluster_names(names)
        
        assert inference.cluster_names == names
    
    def test_single_prediction(self, trained_models, sample_data):
        """Test single sample prediction"""
        model_path, scaler_path = trained_models
        inference = SegmentationInference(model_path, scaler_path)
        
        result = inference.predict(sample_data[0])
        
        assert 'cluster' in result
        assert 'cluster_name' in result
        assert isinstance(result['cluster'], int)
    
    def test_batch_prediction(self, trained_models, sample_data):
        """Test batch prediction"""
        model_path, scaler_path = trained_models
        inference = SegmentationInference(model_path, scaler_path)
        
        predictions = inference.predict_batch(sample_data[:10])
        
        assert len(predictions) == 10
        assert all(isinstance(p, (int, np.integer)) for p in predictions)
    
    def test_segment_sizes(self, trained_models, sample_data):
        """Test segment size computation"""
        model_path, scaler_path = trained_models
        inference = SegmentationInference(model_path, scaler_path)
        
        sizes = inference.get_segment_sizes(sample_data)
        
        assert isinstance(sizes, dict)
        assert sum(sizes.values()) == len(sample_data)
        assert all(v > 0 for v in sizes.values())
    
    def test_preprocess(self, trained_models, sample_data):
        """Test preprocessing in inference"""
        model_path, scaler_path = trained_models
        inference = SegmentationInference(model_path, scaler_path)
        
        X_scaled = inference.preprocess(sample_data[:5])
        
        assert X_scaled.shape[0] == 5
        assert X_scaled.shape[1] == sample_data.shape[1]
