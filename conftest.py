"""
Root conftest.py — ensures the project root is on sys.path for pytest.
Run tests from the project root: pytest tests/ -v
"""
import sys
from pathlib import Path

# Add the project root to sys.path so `app` can be imported
sys.path.insert(0, str(Path(__file__).parent))
