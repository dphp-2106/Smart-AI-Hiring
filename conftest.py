# conftest.py — project root level
# Adds src to sys.path for all test modules
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
