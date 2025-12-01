"""
PySpark Survival Analysis Package

A distributed computing package for survival analysis that overcomes
memory limitations of traditional Python packages.
"""

__version__ = "0.1.0"
__author__ = "PySpark Survival Analysis Team"

from .core import SurvivalAnalysis
from .estimators import KaplanMeier, NelsonAalen

__all__ = [
    "SurvivalAnalysis",
    "KaplanMeier", 
    "NelsonAalen"
]