"""
Data Building Tools for Qwen3-Embedding

This package provides tools for building training and test datasets
for e-commerce product matching tasks.
"""

from .product_matching_builder import (
    ProductMatchingDataBuilder,
    ProductMatchingConfig
)

from .synthetic_data_generator import (
    SyntheticDataGenerator,
    SyntheticDataConfig
)

__all__ = [
    'ProductMatchingDataBuilder',
    'ProductMatchingConfig',
    'SyntheticDataGenerator',
    'SyntheticDataConfig',
]

__version__ = '1.0.0'
