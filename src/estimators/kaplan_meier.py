"""
Kaplan-Meier Estimator

Distributed implementation of the Kaplan-Meier survival estimator.
"""

import logging
from typing import Optional, Dict, Any
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lit, exp, log, spark_sum, count
from pyspark.sql.window import Window

from .base import BaseEstimator


class KaplanMeier(BaseEstimator):
    """
    Distributed Kaplan-Meier survival estimator.
    
    The Kaplan-Meier estimator calculates the probability of survival
    beyond a given time point using the product-limit formula.
    """
    
    def __init__(self, spark_session: SparkSession, config: Optional[Dict[str, Any]] = None):
        """
        Initialize KaplanMeier estimator.
        
        Args:
            spark_session: PySpark SparkSession
            config: Configuration dictionary
        """
        super().__init__(spark_session, config)
        self.logger = logging.getLogger(__name__)
        
        # Kaplan-Meier specific configuration
        self.km_config = {
            'min_at_risk_for_ci': 5,  # Minimum at-risk subjects for CI calculation
            'greenwood_variance': True,  # Use Greenwood's variance formula
            'handle_ties': True  # Handle tied event times
        }
        
        # Merge with base config
        self.config = {**self.config, **self.km_config}
    
    def fit(self, df: DataFrame, **kwargs) -> DataFrame:
        """
        Fit Kaplan-Meier estimator to survival data.
        
        Args:
            df: Input DataFrame with survival data
            **kwargs: Additional parameters (overrides config)
            
        Returns:
            DataFrame with Kaplan-Meier survival estimates
        """
        self.logger.info("Fitting Kaplan-Meier estimator")
        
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
        
        # Compute Kaplan-Meier estimates
        km_estimates = self._compute_kaplan_meier_estimates(global_stats)
        
        # Calculate confidence intervals
        km_estimates_with_ci = self._calculate_confidence_intervals(km_estimates)
        
        self.logger.info("Kaplan-Meier estimation complete")
        return km_estimates_with_ci
    
    def _compute_kaplan_meier_estimates(self, global_stats: DataFrame) -> DataFrame:
        """
        Compute final Kaplan-Meier survival estimates from global statistics.
        
        Args:
            global_stats: DataFrame with global statistics
            
        Returns:
            DataFrame with Kaplan-Meier estimates
        """
        self.logger.info("Computing Kaplan-Meier estimates from global statistics")
        
        # Use the global aggregator's Kaplan-Meier computation
        km_estimates = self.global_aggregator.compute_kaplan_meier_estimates(global_stats)
        
        # Add estimator-specific metadata
        km_estimates = km_estimates.withColumn('estimator', lit('kaplan_meier'))
        
        return km_estimates
    
    def _calculate_confidence_intervals(self, km_estimates: DataFrame) -> DataFrame:
        """
        Calculate confidence intervals for Kaplan-Meier estimates.
        
        Args:
            km_estimates: DataFrame with Kaplan-Meier estimates
            
        Returns:
            DataFrame with confidence intervals
        """
        self.logger.info("Calculating Kaplan-Meier confidence intervals")
        
        # Use the result distributor's stratified CI calculation
        if self.config['group_col'] and self.config['group_col'] in km_estimates.columns:
            km_with_ci = self.result_distributor.calculate_stratified_confidence_intervals(km_estimates)
        else:
            km_with_ci = km_estimates
        
        # Calculate median survival times
        km_with_ci = self.result_distributor.calculate_median_survival(km_with_ci)
        
        # Add additional Kaplan-Meier specific statistics
        km_with_ci = km_with_ci.withColumn(
            'survival_at_risk_ratio',
            when(col('total_at_risk') > 0, col('km_survival') / col('total_at_risk')).otherwise(0.0)
        )
        
        return km_with_ci
    
    def compare_groups(self, df: DataFrame, group_col: str, 
                      reference_group: Optional[str] = None) -> DataFrame:
        """
        Compare survival between groups using Kaplan-Meier estimates.
        
        Args:
            df: Input DataFrame
            group_col: Column name for group comparison
            reference_group: Reference group for comparison (None for all pairwise)
            
        Returns:
            DataFrame with group comparison results
        """
        self.logger.info(f"Comparing groups using Kaplan-Meier estimator")
        
        # Temporarily set group column
        original_group_col = self.config['group_col']
        self.config['group_col'] = group_col
        
        try:
            # Fit Kaplan-Meier for all groups
            results = self.fit(df)
            
            # Calculate group-specific statistics
            group_stats = results.groupBy(group_col).agg(
                spark_sum('total_events').alias('total_events'),
                spark_max('total_at_risk').alias('initial_at_risk'),
                spark_max('km_survival').alias('final_survival')
            )
            
            # Calculate log-rank test statistics (simplified implementation)
            comparison_results = self._calculate_logrank_statistics(results, group_col)
            
            return comparison_results
            
        finally:
            # Restore original group column
            self.config['group_col'] = original_group_col
    
    def _calculate_logrank_statistics(self, km_results: DataFrame, group_col: str) -> DataFrame:
        """
        Calculate log-rank test statistics for group comparison.
        
        Args:
            km_results: DataFrame with Kaplan-Meier results by group
            group_col: Column name for groups
            
        Returns:
            DataFrame with log-rank test results
        """
        self.logger.info("Calculating log-rank test statistics")
        
        # This is a simplified log-rank implementation
        # In practice, you would implement the full log-rank test
        
        # Calculate observed vs expected events for each group
        logrank_calc = km_results.withColumn(
            'group_weight',
            spark_sum('total_events').over(
                Window.partitionBy('time_point').orderBy('time_point')
            )
        ).withColumn(
            'expected_events',
            when(col('total_events') > 0,
                 col('total_events') * col('group_weight') / col('total_at_risk')
            ).otherwise(0.0)
        )
        
        # Calculate log-rank statistic
        logrank_stat = logrank_calc.groupBy(group_col).agg(
            spark_sum('total_events').alias('observed_events'),
            spark_sum('expected_events').alias('expected_events')
        ).withColumn(
            'logrank_contribution',
            when(col('expected_events') > 0,
                 (col('observed_events') - col('expected_events')) ** 2 / col('expected_events')
            ).otherwise(0.0)
        )
        
        return logrank_stat
    
    def bootstrap_confidence_intervals(self, df: DataFrame, 
                                     bootstrap_samples: int = 100) -> DataFrame:
        """
        Calculate bootstrap confidence intervals for Kaplan-Meier estimates.
        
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
    
    def predict_survival_probability(self, results: DataFrame, time_points: list) -> DataFrame:
        """
        Predict survival probability at specific time points.
        
        Args:
            results: DataFrame with Kaplan-Meier results
            time_points: List of time points to predict
            
        Returns:
            DataFrame with survival probability predictions
        """
        self.logger.info(f"Predicting survival probabilities at time points: {time_points}")
        
        # Create a DataFrame with the time points
        time_points_df = self.spark.createDataFrame(
            [(float(t),) for t in time_points],
            ['prediction_time']
        )
        
        # Join with results to find closest time points
        predictions = time_points_df.join(
            results,
            time_points_df.prediction_time <= results.time_point,
            'left'
        ).groupBy('prediction_time').agg(
            spark_sum('total_events').alias('total_events'),
            spark_max('total_at_risk').alias('total_at_risk'),
            spark_max('km_survival').alias('survival_probability')
        ).orderBy('prediction_time')
        
        return predictions
    
    def get_median_survival(self, results: DataFrame) -> Dict[str, float]:
        """
        Get median survival times for each group.
        
        Args:
            results: DataFrame with Kaplan-Meier results
            
        Returns:
            Dictionary with median survival times by group
        """
        self.logger.info("Calculating median survival times")
        
        if 'group' in results.columns:
            # Stratified analysis
            median_results = results.filter(col('km_survival') <= 0.5)\
                                  .groupBy('group')\
                                  .agg(
                                      col('time_point').alias('median_survival'),
                                      col('km_survival').alias('survival_at_median')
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
            median_row = results.filter(col('km_survival') <= 0.5)\
                              .orderBy(col('km_survival').desc())\
                              .first()
            
            if median_row:
                median_survival = {
                    'overall': {
                        'median_survival_time': median_row['time_point'],
                        'survival_at_median': median_row['km_survival']
                    }
                }
            else:
                median_survival = {'overall': {'median_survival_time': None, 'survival_at_median': None}}
        
        return median_survival