"""
Test fixtures and configurations
"""

import pytest
import numpy as np
import tempfile
import os


@pytest.fixture
def sample_data():
    """Create sample clustering data"""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    return X


@pytest.fixture
def temp_model_dir():
    """Create temporary directory for model files"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup
    for file in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, file))
    os.rmdir(temp_dir)
