"""
Data loading and preprocessing module for customer segmentation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any
import joblib


class DataLoader:
    """Load and preprocess customer data for clustering"""
    
    def __init__(self, filepath: str = None):
        """
        Initialize DataLoader
        
        Args:
            filepath: Path to CSV file
        """
        self.filepath = filepath
        self.df = None
        self.X = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self) -> pd.DataFrame:
        """Load CSV data"""
        if self.filepath:
            self.df = pd.read_csv(self.filepath)
            print(f"✓ Loaded {len(self.df)} samples with {self.df.shape[1]} columns")
        return self.df
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get basic statistics about the dataset"""
        if self.df is None:
            self.load_data()
        
        return {
            "total_samples": len(self.df),
            "total_features": self.df.shape[1],
            "missing_values": self.df.isnull().sum().to_dict(),
            "data_types": self.df.dtypes.to_dict(),
            "numeric_summary": self.df.describe().to_dict(),
        }
    
    def preprocess(self, drop_columns: list = None, scale: bool = True) -> np.ndarray:
        """
        Preprocess data: handle missing values, select features, scale
        
        Args:
            drop_columns: Columns to drop (e.g., ID columns)
            scale: Whether to apply StandardScaler
            
        Returns:
            Preprocessed feature matrix
        """
        if self.df is None:
            self.load_data()
        
        X = self.df.copy()
        
        # Drop specified columns
        if drop_columns:
            X = X.drop(columns=drop_columns, errors='ignore')
        
        # Handle missing values
        X = X.dropna()
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Convert to numpy
        X_values = X.values
        
        # Scale features
        if scale:
            X_values = self.scaler.fit_transform(X_values)
            print(f"✓ Data scaled using StandardScaler")
        
        self.X = X_values
        print(f"✓ Features: {self.feature_names}")
        print(f"✓ Shape: {X_values.shape}")
        
        return X_values
    
    def save_scaler(self, filepath: str) -> None:
        """Save scaler for production use"""
        joblib.dump(self.scaler, filepath)
        print(f"✓ Scaler saved to {filepath}")
    
    def load_scaler(self, filepath: str) -> None:
        """Load pre-trained scaler"""
        self.scaler = joblib.load(filepath)
        print(f"✓ Scaler loaded from {filepath}")
    
    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Transform scaled data back to original scale"""
        return self.scaler.inverse_transform(X_scaled)
