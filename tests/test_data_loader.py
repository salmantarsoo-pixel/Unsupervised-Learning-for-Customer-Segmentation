"""
Unit tests for data loading module
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from src.data_loader import DataLoader


class TestDataLoader:
    """Test DataLoader functionality"""
    
    def test_create_data_loader(self):
        """Test DataLoader initialization"""
        loader = DataLoader()
        assert loader.filepath is None
        assert loader.df is None
        assert loader.X is None
    
    def test_load_csv(self):
        """Test loading CSV file"""
        # Create temporary CSV
        data = {
            'Feature1': [1.0, 2.0, 3.0],
            'Feature2': [4.0, 5.0, 6.0],
        }
        df = pd.DataFrame(data)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            df.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            loader = DataLoader(temp_path)
            loaded_df = loader.load_data()
            
            assert loaded_df is not None
            assert len(loaded_df) == 3
            assert list(loaded_df.columns) == ['Feature1', 'Feature2']
        finally:
            os.unlink(temp_path)
    
    def test_preprocess_scaling(self, sample_data):
        """Test data scaling"""
        loader = DataLoader()
        loader.df = pd.DataFrame(sample_data)
        loader.feature_names = [f'Feature_{i}' for i in range(sample_data.shape[1])]
        
        X_scaled = loader.preprocess(scale=True)
        
        # Check scaling worked
        assert X_scaled.shape == sample_data.shape
        assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-6)
        assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-6)
    
    def test_save_load_scaler(self, sample_data, temp_model_dir):
        """Test scaler persistence"""
        loader = DataLoader()
        loader.df = pd.DataFrame(sample_data)
        loader.feature_names = [f'Feature_{i}' for i in range(sample_data.shape[1])]
        
        # Preprocess and save
        X_scaled = loader.preprocess(scale=True)
        scaler_path = os.path.join(temp_model_dir, 'scaler.pkl')
        loader.save_scaler(scaler_path)
        
        # Load and verify
        loader2 = DataLoader()
        loader2.load_scaler(scaler_path)
        X_test = np.random.randn(5, sample_data.shape[1])
        X_transformed = loader2.scaler.transform(X_test)
        
        assert X_transformed.shape == X_test.shape
    
    def test_get_statistics(self, sample_data):
        """Test statistics computation"""
        loader = DataLoader()
        loader.df = pd.DataFrame(sample_data)
        
        stats = loader.get_statistics()
        
        assert 'total_samples' in stats
        assert 'total_features' in stats
        assert stats['total_samples'] == sample_data.shape[0]
        assert stats['total_features'] == sample_data.shape[1]
