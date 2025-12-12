# Contributing to Customer Segmentation Project

Thank you for your interest in contributing! This document provides guidelines for contributing code, documentation, and bug reports.

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Assume good intentions
- Report violations to salman.tarsoo@gmail.com

## Getting Started

### 1. Fork and Clone
```bash
git clone https://github.com/YOUR_USERNAME/customer-segmentation.git
cd customer-segmentation
git remote add upstream https://github.com/salmantarsoo-pixel/customer-segmentation.git
```

### 2. Create Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 3. Create Feature Branch
```bash
git checkout -b feature/your-feature-name
```

## Contribution Types

### Bug Reports
**Template:**
```markdown
**Describe the bug**
Clear description of what's wrong

**Reproduce**
Steps to reproduce the issue

**Expected behavior**
What should happen

**Environment**
- Python version: 3.8+
- scikit-learn version: 1.3.0
- OS: Windows/Linux/Mac
```

### Feature Requests
**Template:**
```markdown
**Feature description**
What functionality is needed?

**Motivation**
Why is this important?

**Implementation approach**
Your suggested approach (optional)
```

### Pull Requests

#### Before Submitting
1. ✅ Code follows PEP 8 style guide
2. ✅ All tests pass: `pytest tests/ -v`
3. ✅ Coverage > 85%: `pytest tests/ --cov=src`
4. ✅ Documentation updated
5. ✅ Commit messages are clear

#### Code Style

**Python Style Guide:**
```python
# Good: Clear, documented code
def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Evaluate clustering quality using multiple metrics.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        labels: Cluster assignments (n_samples,)
        
    Returns:
        Dictionary with silhouette, davies_bouldin, calinski_harabasz scores
    """
    return {
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }
```

**Requirements:**
- Type hints for all functions
- Google-style docstrings
- Clear variable names
- Comments for complex logic
- No magic numbers

#### Testing Requirements
```python
# Every module should have unit tests
def test_evaluate_clustering(sample_data):
    """Test metric computation"""
    labels = np.array([0, 0, 1, 1, 2, 2])
    metrics = evaluate_clustering(sample_data, labels)
    
    assert 'silhouette' in metrics
    assert isinstance(metrics['silhouette'], float)
    assert -1 <= metrics['silhouette'] <= 1
```

**Testing Best Practices:**
- Aim for > 85% code coverage
- Test both happy path and edge cases
- Use fixtures for reusable test data
- Use parametrize for multiple scenarios
- Run tests locally before submitting

#### Documentation
```python
# Update docstrings for changed functions
def fit(self, X: np.ndarray) -> 'KMeansClustering':
    """
    Fit K-Means model to data.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        
    Returns:
        Self for method chaining
        
    Raises:
        ValueError: If X is empty or has wrong shape
        
    Example:
        >>> kmeans = KMeansClustering(n_clusters=3)
        >>> kmeans.fit(X_train)
        >>> labels = kmeans.predict(X_test)
    """
```

## Development Workflow

### 1. Make Changes
```bash
# Edit files
nano src/clustering.py

# Run tests
pytest tests/test_clustering.py -v

# Check coverage
pytest tests/ --cov=src --cov-report=term-missing
```

### 2. Format and Lint
```bash
# Format code (optional but recommended)
black src/ tests/

# Check style
flake8 src/ tests/

# Type checking
mypy src/
```

### 3. Commit Changes
```bash
git add .
git commit -m "Add feature: improve clustering evaluation"
```

**Commit Message Format:**
```
Type: Brief description (50 chars max)

Detailed explanation of changes, motivation, and impact
if needed (72 chars per line).

Fixes #123 (if applicable)
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `test`: Tests
- `refactor`: Code restructuring
- `perf`: Performance improvement

### 4. Push and Create PR
```bash
git push origin feature/your-feature-name
```

Then create PR on GitHub with:
- Clear title and description
- Link to related issues (#123)
- Screenshots/examples if applicable
- Checklist of testing and documentation

## Review Process

1. **Automated Checks**
   - Tests run automatically
   - Coverage must not decrease
   - Code style validation

2. **Code Review**
   - At least one maintainer review
   - Constructive feedback
   - Request changes if needed

3. **Approval**
   - Tests pass
   - Coverage acceptable
   - Documentation complete
   - Maintainer approval

4. **Merge**
   - Squash commits if many
   - Merge to main branch
   - Close related issues

## File Structure for Contributions

### Adding New Feature
```
src/
├── new_module.py          # Your new code
└── __init__.py            # Update imports

tests/
└── test_new_module.py     # Corresponding tests

examples/
└── example_new_feature.py # Usage example (if appropriate)
```

### Updating Documentation
```
README.md                  # Main docs
MODEL_CARD.md              # Model specs
CONTRIBUTING.md            # This file
```

## Running Full Test Suite

```bash
# Install test dependencies
pip install -r requirements.txt
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html  # View report

# Run specific test file
pytest tests/test_clustering.py -v

# Run specific test
pytest tests/test_clustering.py::TestKMeansClustering::test_fit_kmeans -v
```

## Common Issues

### Import Errors
```bash
# Ensure package is installed in development mode
pip install -e .

# Verify PYTHONPATH includes project root
echo $PYTHONPATH
```

### Test Failures
```bash
# Check if dependencies are installed
pip install -r requirements.txt

# Run single test for debugging
pytest tests/test_clustering.py::test_fit_kmeans -vv -s
```

### Coverage Issues
```bash
# Identify uncovered code
pytest tests/ --cov=src --cov-report=term-missing

# Focus on specific file
pytest tests/ --cov=src.clustering --cov-report=term-missing
```

## Release Process

Version numbering follows [Semantic Versioning](https://semver.org/):
- MAJOR: Breaking changes
- MINOR: New features (backward compatible)
- PATCH: Bug fixes

Example: v1.0.0 → v1.1.0 (new feature) → v1.1.1 (bug fix)

## Getting Help

- **Questions**: Open a discussion or issue
- **Bug**: Create bug report issue
- **Feature**: Create feature request issue
- **Email**: salman.tarsoo@gmail.com

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Additional Resources

- [Python Style Guide (PEP 8)](https://www.python.org/dev/peps/pep-0008/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Semantic Versioning](https://semver.org/)
- [Conventional Commits](https://www.conventionalcommits.org/)

---

**Thank you for contributing!**
