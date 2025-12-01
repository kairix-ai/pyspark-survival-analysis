"""
Configuration Settings for PySpark Survival Analysis

Provides default configurations and configuration management.
"""

import os
from typing import Dict, Any, Optional


class SurvivalAnalysisConfig:
    """
    Configuration class for PySpark Survival Analysis.
    """
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize configuration.
        
        Args:
            config_dict: Optional configuration dictionary to override defaults
        """
        self._config = self._get_default_config()
        
        if config_dict:
            self._config.update(config_dict)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration settings.
        
        Returns:
            Dictionary with default configuration
        """
        return {
            # Data column names
            'duration_col': 'duration',
            'event_col': 'event_observed',
            'group_col': None,
            
            # Statistical parameters
            'confidence_level': 0.95,
            'tie_handling': 'efron',  # 'efron', 'breslow', 'exact', 'none'
            'min_at_risk_for_ci': 5,
            
            # Partitioning parameters
            'partitioning_strategy': 'adaptive',  # 'adaptive', 'fixed', 'salting'
            'target_partition_size': 100000,
            'max_partitions': 100,
            'skew_threshold': 10.0,
            'salting_enabled': True,
            'salting_range': 0.1,
            
            # Performance parameters
            'monitoring_enabled': True,
            'validation_enabled': True,
            'cache_intermediate_results': True,
            'storage_level': 'MEMORY_AND_DISK_SER',
            
            # Output parameters
            'output_format': 'parquet',  # 'parquet', 'csv', 'json'
            'include_confidence_intervals': True,
            'include_bootstrap_ci': False,
            'bootstrap_samples': 100,
            
            # Logging parameters
            'log_level': 'INFO',
            'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'enable_performance_logging': True,
            
            # Spark configuration
            'spark_config': {
                'spark.sql.adaptive.enabled': 'true',
                'spark.sql.adaptive.coalescePartitions.enabled': 'true',
                'spark.sql.adaptive.advisoryPartitionSizeInBytes': '128MB',
                'spark.serializer': 'org.apache.spark.serializer.KryoSerializer',
                'spark.sql.execution.arrow.pyspark.enabled': 'true'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        return self._config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value.
        
        Args:
            key: Configuration key
            value: Value to set
        """
        self._config[key] = value
    
    def update(self, config_dict: Dict[str, Any]) -> None:
        """
        Update configuration with dictionary.
        
        Args:
            config_dict: Dictionary with configuration updates
        """
        self._config.update(config_dict)
    
    def get_spark_config(self) -> Dict[str, str]:
        """
        Get Spark-specific configuration.
        
        Returns:
            Dictionary with Spark configuration
        """
        return self._config.get('spark_config', {})
    
    def validate(self) -> Dict[str, Any]:
        """
        Validate configuration settings.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Validate confidence level
        confidence_level = self.get('confidence_level')
        if not (0 < confidence_level < 1):
            validation_results['errors'].append(
                f"confidence_level must be between 0 and 1, got {confidence_level}"
            )
            validation_results['is_valid'] = False
        
        # Validate tie handling method
        tie_handling = self.get('tie_handling')
        valid_tie_methods = ['efron', 'breslow', 'exact', 'none']
        if tie_handling not in valid_tie_methods:
            validation_results['errors'].append(
                f"tie_handling must be one of {valid_tie_methods}, got {tie_handling}"
            )
            validation_results['is_valid'] = False
        
        # Validate partitioning strategy
        partitioning_strategy = self.get('partitioning_strategy')
        valid_strategies = ['adaptive', 'fixed', 'salting']
        if partitioning_strategy not in valid_strategies:
            validation_results['errors'].append(
                f"partitioning_strategy must be one of {valid_strategies}, got {partitioning_strategy}"
            )
            validation_results['is_valid'] = False
        
        # Validate numeric parameters
        numeric_params = [
            ('target_partition_size', 1, float('inf')),
            ('max_partitions', 1, 10000),
            ('skew_threshold', 1.0, float('inf')),
            ('salting_range', 0.0, 1.0),
            ('min_at_risk_for_ci', 1, float('inf'))
        ]
        
        for param_name, min_val, max_val in numeric_params:
            value = self.get(param_name)
            if not isinstance(value, (int, float)) or not (min_val <= value <= max_val):
                validation_results['errors'].append(
                    f"{param_name} must be between {min_val} and {max_val}, got {value}"
                )
                validation_results['is_valid'] = False
        
        # Validate output format
        output_format = self.get('output_format')
        valid_formats = ['parquet', 'csv', 'json']
        if output_format not in valid_formats:
            validation_results['errors'].append(
                f"output_format must be one of {valid_formats}, got {output_format}"
            )
            validation_results['is_valid'] = False
        
        # Add warnings for potentially problematic settings
        if self.get('target_partition_size') > 1000000:
            validation_results['warnings'].append(
                "target_partition_size is very large, may cause memory issues"
            )
        
        if self.get('max_partitions') > 1000:
            validation_results['warnings'].append(
                "max_partitions is very large, may impact performance"
            )
        
        return validation_results
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Configuration dictionary
        """
        return self._config.copy()
    
    def __repr__(self) -> str:
        return f"SurvivalAnalysisConfig({self._config})"


# Default configuration instance
default_config = SurvivalAnalysisConfig()


def load_config_from_env() -> SurvivalAnalysisConfig:
    """
    Load configuration from environment variables.
    
    Returns:
        Configuration loaded from environment
    """
    config_dict = {}
    
    # Map environment variables to configuration keys
    env_mappings = {
        'SURVIVAL_DURATION_COL': 'duration_col',
        'SURVIVAL_EVENT_COL': 'event_col',
        'SURVIVAL_GROUP_COL': 'group_col',
        'SURVIVAL_CONFIDENCE_LEVEL': ('confidence_level', float),
        'SURVIVAL_TIE_HANDLING': 'tie_handling',
        'SURVIVAL_PARTITIONING_STRATEGY': 'partitioning_strategy',
        'SURVIVAL_TARGET_PARTITION_SIZE': ('target_partition_size', int),
        'SURVIVAL_MAX_PARTITIONS': ('max_partitions', int),
        'SURVIVAL_OUTPUT_FORMAT': 'output_format',
        'SURVIVAL_LOG_LEVEL': 'log_level',
        'SURVIVAL_MONITORING_ENABLED': ('monitoring_enabled', lambda x: x.lower() == 'true'),
        'SURVIVAL_VALIDATION_ENABLED': ('validation_enabled', lambda x: x.lower() == 'true')
    }
    
    for env_var, config_key in env_mappings.items():
        env_value = os.getenv(env_var)
        if env_value is not None:
            if isinstance(config_key, tuple):
                config_key, converter = config_key
                try:
                    config_dict[config_key] = converter(env_value)
                except (ValueError, TypeError):
                    continue
            else:
                config_dict[config_key] = env_value
    
    return SurvivalAnalysisConfig(config_dict)


def load_config_from_file(file_path: str) -> SurvivalAnalysisConfig:
    """
    Load configuration from JSON file.
    
    Args:
        file_path: Path to configuration file
        
    Returns:
        Configuration loaded from file
    """
    import json
    
    try:
        with open(file_path, 'r') as f:
            config_dict = json.load(f)
        return SurvivalAnalysisConfig(config_dict)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise ValueError(f"Error loading configuration from {file_path}: {str(e)}")


def save_config_to_file(config: SurvivalAnalysisConfig, file_path: str) -> None:
    """
    Save configuration to JSON file.
    
    Args:
        config: Configuration to save
        file_path: Path to save configuration file
    """
    import json
    
    try:
        with open(file_path, 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
    except (IOError, TypeError) as e:
        raise ValueError(f"Error saving configuration to {file_path}: {str(e)}")