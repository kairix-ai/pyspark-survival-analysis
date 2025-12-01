"""
Nelson-Aalen Estimator

Distributed implementation of the Nelson-Aalen cumulative hazard estimator.
"""

import logging
from typing import Optional, Dict, Any
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lit, exp, log, spark_sum, count, sqrt
from pyspark.sql.window import Window

from .base import BaseEstimator


class NelsonAalen(BaseEstimator):
    """
    Distributed Nelson-Aalen cumulative hazard estimator.
    
    The Nelson-Aalen estimator provides a non-parametric estimate of the
    cumulative hazard function, from which survival probabilities can be derived.
    """
    
    def __init__(self, spark_session: SparkSession, config: Optional[Dict[str, Any]] = None):
        """
        Initialize NelsonAalen estimator.
        
        Args:
            spark_session: PySpark SparkSession
            config: Configuration dictionary
        """
        super().__init__(spark_session, config)
        self.logger = logging.getLogger(__name__)
        
        # Nelson-Aalen specific configuration
        self.na_config = {
            'min_at_risk_for_ci': 5,  # Minimum at-risk subjects for CI calculation
            'variance_estimation': 'na',  # Use Nelson-Aalen variance formula
            'handle_ties': True  # Handle tied event times
        }
        
        # Merge with base config
        self.config = {**self.config, **self.na_config}
    
    def fit(self, df: DataFrame, **kwargs) -> DataFrame:
        """
        Fit Nelson-Aalen estimator to survival data.
        
        Args:
            df: Input DataFrame with survival data
            **kwargs: Additional parameters (overrides config)
            
        Returns:
            DataFrame with Nelson-Aalen cumulative hazard estimates
        """
        self.logger.info("Fitting Nelson-Aalen estimator")
        
        # Update config with any provided kwargs
        temp_config = {**self.config, **kwargs}
        
        # Preprocess data
        processed_df = self.preprocess_data(df)
        
        # Optimize partitions
        optimized_df = self.optimize_partitions(processed_df)
        
        # Compute local statistics
        local_stats = self.compute_local_statistics(optimized_df)
        
        # Aggregate globally
        global_stats = self.aggregate_globally(local_stats)
        
        # Compute Nelson-Aalen estimates
        na_estimates = self._compute_nelson_aalen_estimates(global_stats)
        
        # Calculate confidence intervals
        na_estimates_with_ci = self._calculate_confidence_intervals(na_estimates)
        
        self.logger.info("Nelson-Aalen estimation complete")
        return na_estimates_with_ci
    
    def _compute_nelson_aalen_estimates(self, global_stats: DataFrame) -> DataFrame:
        """
        Compute final Nelson-Aalen cumulative hazard estimates from global statistics.
        
        Args:
            global_stats: DataFrame with global statistics
            
        Returns:
            DataFrame with Nelson-Aalen estimates
        """
        self.logger.info("Computing Nelson-Aalen estimates from global statistics")
        
        # Use the global aggregator's Nelson-Aalen computation
        na_estimates = self.global_aggregator.compute_nelson_aalen_estimates(global_stats)
        
        # Add estimator-specific metadata
        na_estimates = na_estimates.withColumn('estimator', lit('nelson_aalen'))
        
        return na_estimates
    
    def _calculate_confidence_intervals(self, na_estimates: DataFrame) -> DataFrame:
        """
        Calculate confidence intervals for Nelson-Aalen estimates.
        
        Args:
            na_estimates: DataFrame with Nelson-Aalen estimates
            
        Returns:
            DataFrame with confidence intervals
        """
        self.logger.info("Calculating Nelson-Aalen confidence intervals")
        
        # Use the global aggregator's variance calculation
        na_with_ci = na_estimates
        
        # Calculate median survival times from cumulative hazard
        na_with_ci = self.result_distributor.calculate_median_survival(na_with_ci)
        
        # Add additional Nelson-Aalen specific statistics
        na_with_ci = na_with_ci.withColumn(
            'instantaneous_hazard',
            when(col('total_at_risk') > 0, col('total_events') / col('total_at_risk')).otherwise(0.0)
        ).withColumn(
            'survival_from_hazard',
            exp(-col('cumulative_hazard'))
        )
        
        return na_with_ci
    
    def compare_groups(self, df: DataFrame, group_col: str, 
                      reference_group: Optional[str] = None) -> DataFrame:
        """
        Compare cumulative hazard between groups using Nelson-Aalen estimates.
        
        Args:
            df: Input DataFrame
            group_col: Column name for group comparison
            reference_group: Reference group for comparison (None for all pairwise)
            
        Returns:
            DataFrame with group comparison results
        """
        self.logger.info(f"Comparing groups using Nelson-Aalen estimator")
        
        # Temporarily set group column
        original_group_col = self.config['group_col']
        self.config['group_col'] = group_col
        
        try:
            # Fit Nelson-Aalen for all groups
            results = self.fit(df)
            
            # Calculate group-specific statistics
            group_stats = results.groupBy(group_col).agg(
                spark_sum('total_events').alias('total_events'),
                spark_max('total_at_risk').alias('initial_at_risk'),
                spark_max('cumulative_hazard').alias('final_cumulative_hazard'),
                spark_min('survival_from_hazard').alias('final_survival')
            )
            
            # Calculate hazard ratio statistics (simplified implementation)
            comparison_results = self._calculate_hazard_ratios(results, group_col)
            
            return comparison_results
            
        finally:
            # Restore original group column
            self.config['group_col'] = original_group_col
    
    def _calculate_hazard_ratios(self, na_results: DataFrame, group_col: str) -> DataFrame:
        """
        Calculate hazard ratios for group comparison using Nelson-Aalen estimates.
        
        Args:
            na_results: DataFrame with Nelson-Aalen results by group
            group_col: Column name for groups
            
        Returns:
            DataFrame with hazard ratio results
        """
        self.logger.info("Calculating hazard ratios from Nelson-Aalen estimates")
        
        # This is a simplified hazard ratio calculation
        # In practice, you would implement proper statistical tests
        
        # Calculate cumulative hazard differences
        hazard_ratios = na_results.groupBy(group_col).agg(
            spark_sum('total_events').alias('total_events'),
            spark_max('total_at_risk').alias('initial_at_risk'),
            spark_max('cumulative_hazard').alias('cumulative_hazard')
        ).withColumn(
            'hazard_rate',
            when(col('initial_at_risk') > 0, col('total_events') / col('initial_at_risk')).otherwise(0.0)
        )
        
        return hazard_ratios
    
    def bootstrap_confidence_intervals(self, df: DataFrame, 
                                     bootstrap_samples: int = 100) -> DataFrame:
        """
        Calculate bootstrap confidence intervals for Nelson-Aalen estimates.
        
        Args:
            df: Input DataFrame
            bootstrap_samples: Number of bootstrap samples
            
        Returns:
            DataFrame with bootstrap confidence intervals
        """
        self.logger.info(f"Calculating bootstrap confidence intervals with {bootstrap_samples} samples")
        
        # Use the result distributor's bootstrap CI calculation
        results = self.fit(df)
        bootstrap_results = self.result_distributor.calculate_bootstrap_confidence_intervals(
            results, bootstrap_samples
        )
        
        return bootstrap_results
    
    def predict_cumulative_hazard(self, results: DataFrame, time_points: list) -> DataFrame:
        """
        Predict cumulative hazard at specific time points.
        
        Args:
            results: DataFrame with Nelson-Aalen results
            time_points: List of time points to predict
            
        Returns:
            DataFrame with cumulative hazard predictions
        """
        self.logger.info(f"Predicting cumulative hazard at time points: {time_points}")
        
        # Create a DataFrame with the time points
        time_points_df = self.spark.createDataFrame(
            [(float(t),) for t in time_points],
            ['prediction_time']
        )
        
        # Join with results to find cumulative hazard at time points
        predictions = time_points_df.join(
            results,
            time_points_df.prediction_time <= results.time_point,
            'left'
        ).groupBy('prediction_time').agg(
            spark_sum('total_events').alias('total_events'),
            spark_max('total_at_risk').alias('total_at_risk'),
            spark_max('cumulative_hazard').alias('cumulative_hazard'),
            spark_max('survival_from_hazard').alias('survival_probability')
        ).orderBy('prediction_time')
        
        return predictions
    
    def get_median_survival(self, results: DataFrame) -> Dict[str, float]:
        """
        Get median survival times for each group from cumulative hazard.
        
        Args:
            results: DataFrame with Nelson-Aalen results
            
        Returns:
            Dictionary with median survival times by group
        """
        self.logger.info("Calculating median survival times from cumulative hazard")
        
        if 'group' in results.columns:
            # Stratified analysis
            median_results = results.filter(col('survival_from_hazard') <= 0.5)\
                                  .groupBy('group')\
                                  .agg(
                                      col('time_point').alias('median_survival'),
                                      col('survival_from_hazard').alias('survival_at_median')
                                  )\
                                  .collect()
            
            median_survival = {}
            for row in median_results:
                median_survival[row['group']] = {
                    'median_survival_time': row['median_survival'],
                    'survival_at_median': row['survival_at_median']
                }
        else:
            # Overall analysis
            median_row = results.filter(col('survival_from_hazard') <= 0.5)\
                              .orderBy(col('survival_from_hazard').desc())\
                              .first()
            
            if median_row:
                median_survival = {
                    'overall': {
                        'median_survival_time': median_row['time_point'],
                        'survival_at_median': median_row['survival_from_hazard']
                    }
                }
            else:
                median_survival = {'overall': {'median_survival_time': None, 'survival_at_median': None}}
        
        return median_survival
    
    def convert_to_survival(self, na_results: DataFrame) -> DataFrame:
        """
        Convert Nelson-Aalen cumulative hazard estimates to survival probabilities.
        
        Args:
            na_results: DataFrame with Nelson-Aalen estimates
            
        Returns:
            DataFrame with survival probabilities derived from cumulative hazard
        """
        self.logger.info("Converting Nelson-Aalen estimates to survival probabilities")
        
        survival_from_hazard = na_results.withColumn(
            'hazard_based_survival',
            exp(-col('cumulative_hazard'))
        ).withColumn(
            'survival_difference',
            abs(col('na_survival') - col('hazard_based_survival'))
        )
        
        return survival_from_hazard
    
    def get_hazard_rate_statistics(self, results: DataFrame) -> Dict[str, Any]:
        """
        Get comprehensive hazard rate statistics.
        
        Args:
            results: DataFrame with Nelson-Aalen results
            
        Returns:
            Dictionary with hazard rate statistics
        """
        self.logger.info("Calculating hazard rate statistics")
        
        stats = {}
        
        # Overall hazard statistics
        stats['total_events'] = results.agg(spark_sum('total_events')).collect()[0][0]
        stats['total_at_risk_initial'] = results.agg(spark_max('total_at_risk')).collect()[0][0]
        stats['final_cumulative_hazard'] = results.agg(spark_max('cumulative_hazard')).collect()[0][0]
        stats['final_survival_probability'] = results.agg(spark_min('survival_from_hazard')).collect()[0][0]
        
        # Average hazard rate
        avg_hazard = results.agg(
            spark_sum('instantaneous_hazard') / count(lit(1))
        ).collect()[0][0]
        stats['average_instantaneous_hazard'] = avg_hazard
        
        # Group-specific statistics if stratified
        if 'group' in results.columns:
            group_hazard_stats = results.groupBy('group').agg(
                spark_sum('total_events').alias('total_events'),
                spark_max('total_at_risk').alias('initial_at_risk'),
                spark_max('cumulative_hazard').alias('final_cumulative_hazard'),
                spark_min('survival_from_hazard').alias('final_survival')
            ).collect()
            
            stats['group_hazard_statistics'] = {}
            for row in group_hazard_stats:
                group_name = row['group']
                stats['group_hazard_statistics'][group_name] = {
                    'total_events': row['total_events'],
                    'initial_at_risk': row['initial_at_risk'],
                    'final_cumulative_hazard': row['final_cumulative_hazard'],
                    'final_survival_probability': row['final_survival'],
                    'event_rate': row['total_events'] / row['initial_at_risk']
                }
        
        return stats