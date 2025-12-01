"""
Base Estimator Class

Provides common functionality for all survival analysis estimators.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, lit

from ..core.data_handler import DataHandler
from ..core.partitioning import AdaptivePartitioner
from ..core.local_compute import LocalComputer
from ..core.global_aggregation import GlobalAggregator
from ..core.result_distribution import ResultDistributor


class BaseEstimator(ABC):
    """
    Base class for all survival analysis estimators.
    """
    
    def __init__(self, spark_session: SparkSession, config: Optional[Dict[str, Any]] = None):
        """
        Initialize BaseEstimator.
        
        Args:
            spark_session: PySpark SparkSession
            config: Configuration dictionary
        """
        self.spark = spark_session
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize core components
        self.data_handler = DataHandler(spark_session, self.logger)
        self.partitioner = AdaptivePartitioner(spark_session, self.logger)
        self.local_computer = LocalComputer(spark_session, self.logger)
        self.global_aggregator = GlobalAggregator(spark_session, self.logger)
        self.result_distributor = ResultDistributor(spark_session, self.logger)
        
        # Default configuration
        self.default_config = {
            'duration_col': 'duration',
            'event_col': 'event_observed',
            'group_col': None,
            'confidence_level': 0.95,
            'tie_handling': 'efron',
            'partitioning_strategy': 'adaptive',
            'target_partition_size': 100000,
            'max_partitions': 100,
            'monitoring_enabled': True,
            'validation_enabled': True
        }
        
        # Merge with provided config
        self.config = {**self.default_config, **self.config}
    
    @abstractmethod
    def fit(self, df: DataFrame, **kwargs) -> DataFrame:
        """
        Fit the estimator to survival data.
        
        Args:
            df: Input DataFrame with survival data
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with survival analysis results
        """
        pass
    
    def preprocess_data(self, df: DataFrame) -> DataFrame:
        """
        Preprocess input data for analysis.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Preprocessing data")
        
        # Validate and preprocess data
        processed_df = self.data_handler.preprocess_data(
            df,
            duration_col=self.config['duration_col'],
            event_col=self.config['event_col'],
            group_col=self.config['group_col']
        )
        
        # Get data statistics
        if self.config['monitoring_enabled']:
            stats = self.data_handler.get_data_statistics(
                processed_df,
                duration_col=self.config['duration_col'],
                event_col=self.config['event_col'],
                group_col=self.config['group_col']
            )
            self.logger.info(f"Data statistics: {stats}")
        
        return processed_df
    
    def optimize_partitions(self, df: DataFrame) -> DataFrame:
        """
        Optimize data partitioning for survival analysis.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Optimized DataFrame
        """
        self.logger.info("Optimizing data partitioning")
        
        # Apply adaptive partitioning
        optimized_df = self.partitioner.optimize_for_survival_analysis(
            df,
            duration_col=self.config['duration_col']
        )
        
        # Log partition statistics
        if self.config['monitoring_enabled']:
            partition_summary = self.local_computer.get_partition_summary(optimized_df)
            self.logger.info(f"Partition summary: {partition_summary}")
        
        return optimized_df
    
    def compute_local_statistics(self, df: DataFrame) -> DataFrame:
        """
        Compute local statistics within partitions.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with local statistics
        """
        self.logger.info("Computing local statistics")
        
        # Compute local risk sets
        local_stats = self.local_computer.compute_local_risk_sets(
            df,
            duration_col=self.config['duration_col'],
            event_col=self.config['event_col'],
            group_col=self.config['group_col']
        )
        
        # Handle ties if specified
        if self.config['tie_handling'] != 'none':
            local_stats = self.local_computer.handle_ties(
                local_stats,
                method=self.config['tie_handling']
            )
        
        return local_stats
    
    def aggregate_globally(self, local_stats: DataFrame) -> DataFrame:
        """
        Aggregate local statistics globally.
        
        Args:
            local_stats: DataFrame with local statistics
            
        Returns:
            DataFrame with global statistics
        """
        self.logger.info("Aggregating statistics globally")
        
        # Aggregate local statistics
        global_stats = self.global_aggregator.aggregate_local_statistics(local_stats)
        
        # Validate global statistics
        if self.config['validation_enabled']:
            # Note: This would need the original preprocessed data
            # validation_results = self.global_aggregator.validate_global_statistics(
            #     global_stats, original_df
            # )
            # self.logger.info(f"Validation results: {validation_results}")
            pass
        
        return global_stats
    
    def calculate_confidence_intervals(self, results: DataFrame) -> DataFrame:
        """
        Calculate confidence intervals for survival estimates.
        
        Args:
            results: DataFrame with survival estimates
            
        Returns:
            DataFrame with confidence intervals
        """
        self.logger.info("Calculating confidence intervals")
        
        # Calculate stratified confidence intervals if needed
        if self.config['group_col'] and self.config['group_col'] in results.columns:
            results_with_ci = self.result_distributor.calculate_stratified_confidence_intervals(results)
        else:
            # For overall analysis, use the built-in CI from global aggregator
            results_with_ci = results
        
        # Calculate median survival
        results_with_ci = self.result_distributor.calculate_median_survival(results_with_ci)
        
        return results_with_ci
    
    def generate_summary(self, results: DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics from results.
        
        Args:
            results: DataFrame with survival analysis results
            
        Returns:
            Dictionary with summary statistics
        """
        self.logger.info("Generating summary statistics")
        
        summary = self.result_distributor.generate_summary_report(results)
        
        # Add estimator-specific information
        summary['estimator_type'] = self.__class__.__name__
        summary['configuration'] = self.config
        
        return summary
    
    def export_results(self, results: DataFrame, output_path: str, 
                      format: str = 'parquet', include_ci: bool = True) -> None:
        """
        Export results to file.
        
        Args:
            results: DataFrame with survival analysis results
            output_path: Path to output file
            format: Output format ('parquet', 'csv', 'json')
            include_ci: Whether to include confidence intervals
        """
        self.logger.info(f"Exporting results to {output_path}")
        
        self.result_distributor.export_detailed_results(
            results, output_path, format, include_ci
        )
    
    def fit_with_monitoring(self, df: DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Fit estimator with comprehensive monitoring and logging.
        
        Args:
            df: Input DataFrame
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with results and monitoring information
        """
        monitoring_info = {
            'start_time': None,
            'end_time': None,
            'data_preprocessing_time': None,
            'partitioning_time': None,
            'local_computation_time': None,
            'global_aggregation_time': None,
            'confidence_interval_time': None,
            'total_records_processed': None,
            'num_partitions': None,
            'final_results': None,
            'summary': None
        }
        
        try:
            # Record start time
            import time
            monitoring_info['start_time'] = time.time()
            
            # Preprocess data
            start_time = time.time()
            processed_df = self.preprocess_data(df)
            monitoring_info['data_preprocessing_time'] = time.time() - start_time
            
            # Optimize partitions
            start_time = time.time()
            optimized_df = self.optimize_partitions(processed_df)
            monitoring_info['partitioning_time'] = time.time() - start_time
            monitoring_info['num_partitions'] = optimized_df.rdd.getNumPartitions()
            
            # Compute local statistics
            start_time = time.time()
            local_stats = self.compute_local_statistics(optimized_df)
            monitoring_info['local_computation_time'] = time.time() - start_time
            
            # Aggregate globally
            start_time = time.time()
            global_stats = self.aggregate_globally(local_stats)
            monitoring_info['global_aggregation_time'] = time.time() - start_time
            
            # Fit the specific estimator
            start_time = time.time()
            results = self.fit(df, **kwargs)
            monitoring_info['confidence_interval_time'] = time.time() - start_time
            
            # Calculate confidence intervals
            results_with_ci = self.calculate_confidence_intervals(results)
            
            # Record end time
            monitoring_info['end_time'] = time.time()
            monitoring_info['total_records_processed'] = processed_df.count()
            
            # Generate summary
            summary = self.generate_summary(results_with_ci)
            monitoring_info['summary'] = summary
            monitoring_info['final_results'] = results_with_ci
            
            self.logger.info("Fit with monitoring completed successfully")
            
        except Exception as e:
            self.logger.error(f"Error during fit with monitoring: {str(e)}")
            raise
        
        return monitoring_info