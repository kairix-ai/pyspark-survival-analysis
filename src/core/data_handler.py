"""
Data Handler Module

Handles data loading, validation, and preprocessing for survival analysis.
"""

import logging
from typing import Optional, Dict, Any
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, count, sum as spark_sum, isnan, isnull
from pyspark.sql.types import DoubleType, IntegerType, StringType
import pyspark.sql.types as T


class DataHandler:
    """
    Handles data loading, validation, and preprocessing for survival analysis.
    """
    
    def __init__(self, spark_session: SparkSession, logger: Optional[logging.Logger] = None):
        """
        Initialize DataHandler.
        
        Args:
            spark_session: PySpark SparkSession
            logger: Optional logger instance
        """
        self.spark = spark_session
        self.logger = logger or logging.getLogger(__name__)
        
        # Expected schema for survival data
        self.expected_schema = {
            'id': StringType(),
            'group': StringType(),  # Optional for stratified analysis
            'duration': DoubleType(),
            'event_observed': IntegerType()
        }
    
    def validate_schema(self, df: DataFrame, required_columns: list = None) -> bool:
        """
        Validate that DataFrame has the expected schema.
        
        Args:
            df: Input DataFrame
            required_columns: List of required column names
            
        Returns:
            True if schema is valid, raises ValueError otherwise
        """
        if required_columns is None:
            required_columns = ['id', 'duration', 'event_observed']
        
        # Check if all required columns exist
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check data types
        for col_name in required_columns:
            if col_name in df.columns:
                actual_type = dict(df.dtypes)[col_name]
                expected_type = self.expected_schema.get(col_name)
                
                if expected_type and not self._is_compatible_type(actual_type, expected_type):
                    self.logger.warning(
                        f"Column {col_name} has type {actual_type}, "
                        f"expected {expected_type.simpleString()}"
                    )
        
        self.logger.info("Schema validation passed")
        return True
    
    def _is_compatible_type(self, actual_type: str, expected_type) -> bool:
        """
        Check if actual type is compatible with expected type.
        
        Args:
            actual_type: Actual data type from DataFrame
            expected_type: Expected Spark data type
            
        Returns:
            True if types are compatible
        """
        type_mapping = {
            'string': 'str',
            'double': 'float',
            'int': 'int',
            'integer': 'int'
        }
        
        actual_simple = actual_type.lower()
        expected_simple = expected_type.simpleString().lower()
        
        return actual_simple == expected_simple or \
               type_mapping.get(actual_simple) == type_mapping.get(expected_simple)
    
    def preprocess_data(self, df: DataFrame, 
                       duration_col: str = 'duration',
                       event_col: str = 'event_observed',
                       group_col: Optional[str] = None) -> DataFrame:
        """
        Preprocess survival data for analysis.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration/time column
            event_col: Name of event indicator column
            group_col: Optional group column for stratification
            
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Starting data preprocessing")
        
        # Validate schema
        required_cols = [duration_col, event_col]
        if group_col:
            required_cols.append(group_col)
        self.validate_schema(df, required_cols)
        
        # Ensure proper data types
        processed_df = df.withColumn(duration_col, col(duration_col).cast(DoubleType())) \
                        .withColumn(event_col, col(event_col).cast(IntegerType()))
        
        if group_col:
            processed_df = processed_df.withColumn(group_col, col(group_col).cast(StringType()))
        
        # Remove rows with missing values in critical columns
        critical_columns = [duration_col, event_col]
        if group_col:
            critical_columns.append(group_col)
        
        for col_name in critical_columns:
            processed_df = processed_df.filter(~isnull(col_name) & ~isnan(col_name))
        
        # Validate event indicator values
        processed_df = processed_df.filter(
            (col(event_col) == 0) | (col(event_col) == 1)
        )
        
        # Validate duration values
        processed_df = processed_df.filter(col(duration_col) >= 0)
        
        # Log preprocessing statistics
        total_rows = processed_df.count()
        events = processed_df.filter(col(event_col) == 1).count()
        censored = processed_df.filter(col(event_col) == 0).count()
        
        self.logger.info(f"Preprocessing complete:")
        self.logger.info(f"  Total records: {total_rows}")
        self.logger.info(f"  Events: {events}")
        self.logger.info(f"  Censored: {censored}")
        self.logger.info(f"  Event rate: {events/total_rows:.3f}")
        
        return processed_df
    
    def get_data_statistics(self, df: DataFrame, 
                           duration_col: str = 'duration',
                           event_col: str = 'event_observed',
                           group_col: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive data statistics.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            event_col: Name of event column
            group_col: Optional group column
            
        Returns:
            Dictionary containing data statistics
        """
        stats = {}
        
        # Basic counts
        stats['total_records'] = df.count()
        stats['events'] = df.filter(col(event_col) == 1).count()
        stats['censored'] = df.filter(col(event_col) == 0).count()
        stats['event_rate'] = stats['events'] / stats['total_records']
        
        # Duration statistics
        duration_stats = df.select(duration_col).describe().collect()
        for row in duration_stats:
            stats[f'duration_{row["summary"]}'] = float(row[duration_col])
        
        # Group statistics if provided
        if group_col and group_col in df.columns:
            group_stats = df.groupBy(group_col).agg(
                count(lit(1)).alias('count'),
                spark_sum(event_col).alias('events')
            ).collect()
            
            stats['groups'] = {}
            for row in group_stats:
                group_name = row[group_col]
                count_val = row['count']
                events_val = row['events']
                stats['groups'][group_name] = {
                    'count': count_val,
                    'events': events_val,
                    'event_rate': events_val / count_val
                }
        
        return stats
    
    def load_data(self, file_path: str, file_format: str = 'csv', 
                  options: Dict[str, str] = None) -> DataFrame:
        """
        Load survival data from file.
        
        Args:
            file_path: Path to data file
            file_format: File format ('csv', 'parquet', 'json')
            options: Additional options for data loading
            
        Returns:
            Loaded DataFrame
        """
        if options is None:
            options = {}
        
        # Set default options based on format
        if file_format.lower() == 'csv':
            default_options = {
                'header': 'true',
                'inferSchema': 'true'
            }
            default_options.update(options)
            df = self.spark.read.csv(file_path, **default_options)
        elif file_format.lower() == 'parquet':
            df = self.spark.read.parquet(file_path, **options)
        elif file_format.lower() == 'json':
            df = self.spark.read.json(file_path, **options)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        
        self.logger.info(f"Loaded data from {file_path}")
        self.logger.info(f"Schema: {df.schema}")
        
        return df