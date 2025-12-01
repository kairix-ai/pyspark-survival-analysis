"""
Main Survival Analysis Class

Provides the primary interface for distributed survival analysis.
"""

import logging
from typing import Optional, Dict, Any, List
from pyspark.sql import DataFrame, SparkSession

from .data_handler import DataHandler
from .partitioning import AdaptivePartitioner
from .local_compute import LocalComputer
from .global_aggregation import GlobalAggregator
from .result_distribution import ResultDistributor
from ..estimators.kaplan_meier import KaplanMeier
from ..estimators.nelson_aalen import NelsonAalen


class SurvivalAnalysis:
    """
    Main class for distributed survival analysis using PySpark.
    
    This class provides a unified interface for performing survival analysis
    on large datasets that exceed the memory capacity of traditional Python packages.
    """
    
    def __init__(self, spark_session: SparkSession, config: Optional[Dict[str, Any]] = None):
        """
        Initialize SurvivalAnalysis.
        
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
        
        # Initialize estimators
        self.km_estimator = KaplanMeier(spark_session, self.config)
        self.na_estimator = NelsonAalen(spark_session, self.config)
        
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
            'validation_enabled': True,
            'output_format': 'parquet'
        }
        
        # Merge with provided config
        self.config = {**self.default_config, **self.config}
        
        self.logger.info("SurvivalAnalysis initialized")
    
    def kaplan_meier(self, df: DataFrame, 
                    duration_col: Optional[str] = None,
                    event_col: Optional[str] = None,
                    group_col: Optional[str] = None,
                    **kwargs) -> DataFrame:
        """
        Compute Kaplan-Meier survival estimates.
        
        Args:
            df: Input DataFrame with survival data
            duration_col: Name of duration/time column
            event_col: Name of event indicator column
            group_col: Optional group column for stratification
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with Kaplan-Meier survival estimates
        """
        self.logger.info("Computing Kaplan-Meier estimates")
        
        # Update configuration
        config_updates = {}
        if duration_col:
            config_updates['duration_col'] = duration_col
        if event_col:
            config_updates['event_col'] = event_col
        if group_col:
            config_updates['group_col'] = group_col
        config_updates.update(kwargs)
        
        # Update estimator configuration
        self.km_estimator.config.update(config_updates)
        
        # Fit Kaplan-Meier estimator
        results = self.km_estimator.fit(df)
        
        self.logger.info("Kaplan-Meier computation complete")
        return results
    
    def nelson_aalen(self, df: DataFrame,
                    duration_col: Optional[str] = None,
                    event_col: Optional[str] = None,
                    group_col: Optional[str] = None,
                    **kwargs) -> DataFrame:
        """
        Compute Nelson-Aalen cumulative hazard estimates.
        
        Args:
            df: Input DataFrame with survival data
            duration_col: Name of duration/time column
            event_col: Name of event indicator column
            group_col: Optional group column for stratification
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with Nelson-Aalen cumulative hazard estimates
        """
        self.logger.info("Computing Nelson-Aalen estimates")
        
        # Update configuration
        config_updates = {}
        if duration_col:
            config_updates['duration_col'] = duration_col
        if event_col:
            config_updates['event_col'] = event_col
        if group_col:
            config_updates['group_col'] = group_col
        config_updates.update(kwargs)
        
        # Update estimator configuration
        self.na_estimator.config.update(config_updates)
        
        # Fit Nelson-Aalen estimator
        results = self.na_estimator.fit(df)
        
        self.logger.info("Nelson-Aalen computation complete")
        return results
    
    def fit_estimators(self, df: DataFrame,
                      duration_col: Optional[str] = None,
                      event_col: Optional[str] = None,
                      group_col: Optional[str] = None,
                      estimators: Optional[List[str]] = None,
                      **kwargs) -> Dict[str, DataFrame]:
        """
        Fit multiple estimators and return combined results.
        
        Args:
            df: Input DataFrame with survival data
            duration_col: Name of duration/time column
            event_col: Name of event indicator column
            group_col: Optional group column for stratification
            estimators: List of estimators to fit ('kaplan_meier', 'nelson_aalen')
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with results from each estimator
        """
        self.logger.info("Fitting multiple estimators")
        
        if estimators is None:
            estimators = ['kaplan_meier', 'nelson_aalen']
        
        results = {}
        
        # Update configuration
        config_updates = {}
        if duration_col:
            config_updates['duration_col'] = duration_col
        if event_col:
            config_updates['event_col'] = event_col
        if group_col:
            config_updates['group_col'] = group_col
        config_updates.update(kwargs)
        
        # Fit each estimator
        for estimator_name in estimators:
            if estimator_name.lower() == 'kaplan_meier':
                self.km_estimator.config.update(config_updates)
                results['kaplan_meier'] = self.km_estimator.fit(df)
            elif estimator_name.lower() == 'nelson_aalen':
                self.na_estimator.config.update(config_updates)
                results['nelson_aalen'] = self.na_estimator.fit(df)
            else:
                self.logger.warning(f"Unknown estimator: {estimator_name}")
        
        # Combine results if both estimators were fitted
        if len(results) > 1:
            results['combined'] = self._combine_estimator_results(results)
        
        self.logger.info("Multiple estimator fitting complete")
        return results
    
    def _combine_estimator_results(self, results: Dict[str, DataFrame]) -> DataFrame:
        """
        Combine results from multiple estimators.
        
        Args:
            results: Dictionary with results from different estimators
            
        Returns:
            DataFrame with combined results
        """
        self.logger.info("Combining estimator results")
        
        combined = None
        
        if 'kaplan_meier' in results and 'nelson_aalen' in results:
            combined = self.global_aggregator.combine_estimates(
                results['kaplan_meier'],
                results['nelson_aalen']
            )
        
        return combined
    
    def compare_groups(self, df: DataFrame, group_col: str,
                      estimator: str = 'kaplan_meier',
                      reference_group: Optional[str] = None,
                      **kwargs) -> DataFrame:
        """
        Compare survival between groups.
        
        Args:
            df: Input DataFrame
            group_col: Column name for group comparison
            estimator: Estimator to use ('kaplan_meier' or 'nelson_aalen')
            reference_group: Reference group for comparison
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with group comparison results
        """
        self.logger.info(f"Comparing groups using {estimator} estimator")
        
        if estimator.lower() == 'kaplan_meier':
            results = self.km_estimator.compare_groups(df, group_col, reference_group, **kwargs)
        elif estimator.lower() == 'nelson_aalen':
            results = self.na_estimator.compare_groups(df, group_col, reference_group, **kwargs)
        else:
            raise ValueError(f"Unknown estimator: {estimator}")
        
        return results
    
    def bootstrap_confidence_intervals(self, df: DataFrame,
                                     estimator: str = 'kaplan_meier',
                                     bootstrap_samples: int = 100,
                                     **kwargs) -> DataFrame:
        """
        Calculate bootstrap confidence intervals.
        
        Args:
            df: Input DataFrame
            estimator: Estimator to use
            bootstrap_samples: Number of bootstrap samples
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with bootstrap confidence intervals
        """
        self.logger.info(f"Calculating bootstrap confidence intervals for {estimator}")
        
        if estimator.lower() == 'kaplan_meier':
            results = self.km_estimator.bootstrap_confidence_intervals(df, bootstrap_samples, **kwargs)
        elif estimator.lower() == 'nelson_aalen':
            results = self.na_estimator.bootstrap_confidence_intervals(df, bootstrap_samples, **kwargs)
        else:
            raise ValueError(f"Unknown estimator: {estimator}")
        
        return results
    
    def predict_survival(self, results: DataFrame, time_points: List[float],
                        estimator: str = 'kaplan_meier') -> DataFrame:
        """
        Predict survival probabilities at specific time points.
        
        Args:
            results: DataFrame with survival analysis results
            time_points: List of time points to predict
            estimator: Estimator used to generate results
            
        Returns:
            DataFrame with survival probability predictions
        """
        self.logger.info(f"Predicting survival probabilities at time points: {time_points}")
        
        if estimator.lower() == 'kaplan_meier':
            predictions = self.km_estimator.predict_survival_probability(results, time_points)
        elif estimator.lower() == 'nelson_aalen':
            predictions = self.na_estimator.predict_cumulative_hazard(results, time_points)
        else:
            raise ValueError(f"Unknown estimator: {estimator}")
        
        return predictions
    
    def get_median_survival(self, results: DataFrame, 
                           estimator: str = 'kaplan_meier') -> Dict[str, Any]:
        """
        Get median survival times.
        
        Args:
            results: DataFrame with survival analysis results
            estimator: Estimator used to generate results
            
        Returns:
            Dictionary with median survival times
        """
        self.logger.info("Calculating median survival times")
        
        if estimator.lower() == 'kaplan_meier':
            median_survival = self.km_estimator.get_median_survival(results)
        elif estimator.lower() == 'nelson_aalen':
            median_survival = self.na_estimator.get_median_survival(results)
        else:
            raise ValueError(f"Unknown estimator: {estimator}")
        
        return median_survival
    
    def generate_summary_report(self, results: DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive summary report.
        
        Args:
            results: DataFrame with survival analysis results
            
        Returns:
            Dictionary with summary report
        """
        self.logger.info("Generating summary report")
        
        summary = self.result_distributor.generate_summary_report(results)
        
        # Add overall configuration information
        summary['analysis_configuration'] = self.config
        
        return summary
    
    def export_results(self, results: DataFrame, output_path: str,
                      format: Optional[str] = None,
                      include_ci: bool = True) -> None:
        """
        Export results to file.
        
        Args:
            results: DataFrame with survival analysis results
            output_path: Path to output file
            format: Output format ('parquet', 'csv', 'json')
            include_ci: Whether to include confidence intervals
        """
        if format is None:
            format = self.config['output_format']
        
        self.logger.info(f"Exporting results to {output_path}")
        
        self.result_distributor.export_detailed_results(
            results, output_path, format, include_ci
        )
    
    def load_data(self, file_path: str, file_format: str = 'csv',
                  options: Optional[Dict[str, str]] = None) -> DataFrame:
        """
        Load survival data from file.
        
        Args:
            file_path: Path to data file
            file_format: File format ('csv', 'parquet', 'json')
            options: Additional options for data loading
            
        Returns:
            Loaded DataFrame
        """
        self.logger.info(f"Loading data from {file_path}")
        
        df = self.data_handler.load_data(file_path, file_format, options)
        
        # Validate schema
        required_columns = [self.config['duration_col'], self.config['event_col']]
        if self.config['group_col']:
            required_columns.append(self.config['group_col'])
        
        self.data_handler.validate_schema(df, required_columns)
        
        return df
    
    def validate_data(self, df: DataFrame) -> Dict[str, Any]:
        """
        Validate survival data and provide statistics.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with validation results and statistics
        """
        self.logger.info("Validating survival data")
        
        # Get data statistics
        stats = self.data_handler.get_data_statistics(
            df,
            duration_col=self.config['duration_col'],
            event_col=self.config['event_col'],
            group_col=self.config['group_col']
        )
        
        # Add validation checks
        validation_results = {
            'data_statistics': stats,
            'validation_checks': {
                'has_required_columns': True,
                'no_missing_critical_values': True,
                'valid_event_indicators': True,
                'non_negative_durations': True
            }
        }
        
        # Check for missing values in critical columns
        critical_columns = [self.config['duration_col'], self.config['event_col']]
        if self.config['group_col']:
            critical_columns.append(self.config['group_col'])
        
        for col_name in critical_columns:
            if col_name in df.columns:
                missing_count = df.filter(df[col_name].isNull()).count()
                if missing_count > 0:
                    validation_results['validation_checks']['no_missing_critical_values'] = False
                    validation_results[f'missing_{col_name}'] = missing_count
        
        # Check event indicators
        if self.config['event_col'] in df.columns:
            invalid_events = df.filter(~df[self.config['event_col'].isin([0, 1])]).count()
            if invalid_events > 0:
                validation_results['validation_checks']['valid_event_indicators'] = False
                validation_results['invalid_event_indicators'] = invalid_events
        
        # Check duration values
        if self.config['duration_col'] in df.columns:
            negative_durations = df.filter(df[self.config['duration_col']] < 0).count()
            if negative_durations > 0:
                validation_results['validation_checks']['non_negative_durations'] = False
                validation_results['negative_durations'] = negative_durations
        
        self.logger.info(f"Data validation complete: {validation_results}")
        return validation_results