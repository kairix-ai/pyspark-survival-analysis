"""
Setup script for PySpark Survival Analysis package.
"""

from setuptools import setup, find_packages
import os

# Read README file
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

# Read requirements
def read_requirements():
    requirements_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(requirements_path):
        with open(requirements_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return [
        'pyspark>=3.0.0',
        'numpy>=1.19.0',
        'pandas>=1.3.0'
    ]

setup(
    name="pyspark-survival-analysis",
    version="0.1.0",
    author="PySpark Survival Analysis Team",
    author_email="team@example.com",
    description="Distributed survival analysis package for PySpark that overcomes memory limitations of traditional Python packages",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/example/pyspark-survival-analysis",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.7",
    install_requires=read_requirements(),
    extras_require={
        'dev': [
            'pytest>=6.0.0',
            'pytest-cov>=2.10.0',
            'black>=21.0.0',
            'flake8>=3.8.0',
            'mypy>=0.800',
        ],
        'viz': [
            'matplotlib>=3.3.0',
            'seaborn>=0.11.0',
            'plotly>=5.0.0',
        ],
        'docs': [
            'sphinx>=4.0.0',
            'sphinx-rtd-theme>=0.5.0',
        ]
    },
    entry_points={
        'console_scripts': [
            'pyspark-survival=pyspark_survival.cli:main',
        ],
    },
    include_package_data=True,
    package_data={
        'pyspark_survival': ['data/*.csv', 'config/*.json'],
    },
    keywords=[
        'survival-analysis',
        'kaplan-meier',
        'nelson-aalen',
        'pyspark',
        'distributed-computing',
        'big-data',
        'medical-research',
        'bioinformatics',
        'statistics'
    ],
    project_urls={
        'Bug Reports': 'https://github.com/example/pyspark-survival-analysis/issues',
        'Source': 'https://github.com/example/pyspark-survival-analysis',
        'Documentation': 'https://pyspark-survival-analysis.readthedocs.io/',
    },
)