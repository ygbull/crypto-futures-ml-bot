import os
import pytest


@pytest.fixture
def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))