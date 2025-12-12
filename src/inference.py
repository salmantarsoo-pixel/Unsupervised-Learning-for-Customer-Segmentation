"""
Production inference engine for customer segmentation
"""

import numpy as np
import joblib
from typing import Dict, Any, List


class SegmentationInference:
    """Production inference engine for customer segmentation"""
    
    def __init__(self, model_path: str, scaler_path: str):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to saved clustering model
            scaler_path: Path to saved scaler
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.cluster_names = None
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Scaler loaded from {scaler_path}")
    
    def set_cluster_names(self, names: Dict[int, str]) -> None:
        """Set human-readable cluster names"""
        self.cluster_names = names
    
    def preprocess(self, features: np.ndarray) -> np.ndarray:
        """Preprocess features using saved scaler"""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        return self.scaler.transform(features)
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Make a single prediction
        
        Args:
            features: Input features
            
        Returns:
            Prediction with cluster info
        """
        features_scaled = self.preprocess(features)
        cluster = self.model.predict(features_scaled)[0]
        
        result = {
            "cluster": int(cluster),
            "cluster_name": self.cluster_names.get(cluster, f"Cluster {cluster}") if self.cluster_names else f"Cluster {cluster}",
        }
        
        # Add probabilities if available (for GMM)
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(features_scaled)[0]
            result["probabilities"] = {
                f"Cluster {i}": float(p) for i, p in enumerate(proba)
            }
            result["confidence"] = float(proba[cluster])
        
        return result
    
    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Predict cluster labels for batch"""
        features_scaled = self.preprocess(features)
        return self.model.predict(features_scaled)
    
    def get_segment_sizes(self, features: np.ndarray) -> Dict[int, int]:
        """Get customer counts per segment"""
        features_scaled = self.preprocess(features)
        labels = self.model.predict(features_scaled)
        unique, counts = np.unique(labels, return_counts=True)
        return {int(k): int(v) for k, v in zip(unique, counts)}
    
    def get_segment_profiles(self, X_original: np.ndarray, labels: np.ndarray, feature_names: List[str]) -> Dict[int, Dict[str, float]]:
        """Get mean feature values per segment"""
        profiles = {}
        for cluster in np.unique(labels):
            mask = labels == cluster
            profiles[int(cluster)] = {
                feature_names[i]: float(X_original[mask, i].mean())
                for i in range(len(feature_names))
            }
        return profiles
