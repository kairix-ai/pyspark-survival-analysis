"""
Configuration module for PySpark Survival Analysis

Handles configuration management and settings.
"""

from .settings import SurvivalAnalysisConfig, default_config

__all__ = [
    "SurvivalAnalysisConfig",
    "default_config"
]