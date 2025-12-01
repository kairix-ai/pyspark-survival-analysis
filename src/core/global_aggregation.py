"""
Global Aggregation Module

Handles aggregation of local statistics and computation of final survival curves.
"""

import logging
from typing import Optional, Dict, Any, List
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, lit, exp, log, spark_sum, count, when, coalesce,
    broadcast, collect_list, struct, first, last
)
from pyspark.sql.window import Window
import pyspark.sql.types as T


class GlobalAggregator:
    """
    Handles global aggregation of local survival statistics.
    """
    
    def __init__(self, spark_session, logger: Optional[logging.Logger] = None):
        """
        Initialize GlobalAggregator.
        
        Args:
            spark_session: PySpark SparkSession
            logger: Optional logger instance
        """
        self.spark = spark_session
        self.logger = logger or logging.getLogger(__name__)
        
        # Configuration
        self.config = {
            'confidence_level': 0.95,
            'tie_handling': 'efron',
            'min_at_risk': 1
        }
    
    def aggregate_local_statistics(self, local_stats: DataFrame) -> DataFrame:
        """
        Aggregate local statistics from all partitions to compute global statistics.
        
        Args:
            local_stats: DataFrame with local statistics from all partitions
            
        Returns:
            DataFrame with global aggregated statistics
        """
        self.logger.info("Aggregating local statistics globally")
        
        # Determine grouping columns
        group_columns = ['time_point']
        if 'group' in local_stats.columns:
            group_columns.append('group')
        
        # Aggregate across all partitions
        global_stats = local_stats.groupBy(group_columns).agg(
            spark_sum('events').alias('total_events'),
            spark_sum('local_at_risk').alias('total_at_risk'),
            count('partition_id').alias('num_partitions'),
            spark_sum('greenwood_component').alias('total_greenwood_component')
        )
        
        # Calculate global survival probability
        global_stats = global_stats.withColumn(
            'survival_prob',
            when((col('total_events') > 0) & (col('total_at_risk') >= self.config['min_at_risk']),
                 1 - (col('total_events') / col('total_at_risk'))
            ).otherwise(1.0)
        ).withColumn(
            'log_survival_prob',
            when(col('survival_prob') > 0, log(col('survival_prob'))).otherwise(0.0)
        )
        
        self.logger.info("Global statistics aggregation complete")
        return global_stats
    
    def compute_kaplan_meier_estimates(self, global_stats: DataFrame) -> DataFrame:
        """
        Compute final Kaplan-Meier survival estimates.
        
        Args:
            global_stats: DataFrame with global statistics
            
        Returns:
            DataFrame with final Kaplan-Meier estimates
        """
        self.logger.info("Computing Kaplan-Meier estimates")
        
        # Sort by time point (and group if stratified)
        sort_columns = ['time_point']
        if 'group' in global_stats.columns:
            sort_columns.append('group')
        
        global_stats_sorted = global_stats.orderBy(sort_columns)
        
        # Calculate cumulative survival using product-limit formula
        if 'group' in global_stats_sorted.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        km_estimates = global_stats_sorted.withColumn(
            'cumulative_log_survival',
            spark_sum('log_survival_prob').over(window_spec)
        ).withColumn(
            'km_survival',
            exp(col('cumulative_log_survival'))
        )
        
        # Calculate Greenwood's variance for confidence intervals
        km_estimates = self._compute_greenwood_variance(km_estimates)
        
        self.logger.info("Kaplan-Meier estimation complete")
        return km_estimates
    
    def compute_nelson_aalen_estimates(self, global_stats: DataFrame) -> DataFrame:
        """
        Compute final Nelson-Aalen cumulative hazard estimates.
        
        Args:
            global_stats: DataFrame with global statistics
            
        Returns:
            DataFrame with final Nelson-Aalen estimates
        """
        self.logger.info("Computing Nelson-Aalen estimates")
        
        # Sort by time point (and group if stratified)
        sort_columns = ['time_point']
        if 'group' in global_stats.columns:
            sort_columns.append('group')
        
        global_stats_sorted = global_stats.orderBy(sort_columns)
        
        # Calculate cumulative hazard using Nelson-Aalen formula
        if 'group' in global_stats_sorted.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        na_estimates = global_stats_sorted.withColumn(
            'cumulative_hazard',
            spark_sum(col('total_events') / col('total_at_risk')).over(window_spec)
        ).withColumn(
            'na_survival',
            exp(-col('cumulative_hazard'))
        )
        
        # Calculate variance for confidence intervals
        na_estimates = self._compute_nelson_aalen_variance(na_estimates)
        
        self.logger.info("Nelson-Aalen estimation complete")
        return na_estimates
    
    def _compute_greenwood_variance(self, km_estimates: DataFrame) -> DataFrame:
        """
        Compute Greenwood's variance for Kaplan-Meier confidence intervals.
        
        Args:
            km_estimates: DataFrame with Kaplan-Meier estimates
            
        Returns:
            DataFrame with variance estimates
        """
        # Greenwood's formula: Var(log(S(t))) = Σ(d_i / (n_i * (n_i - d_i)))
        variance_calc = km_estimates.withColumn(
            'greenwood_variance_component',
            when(col('total_events') > 0,
                 col('total_events') / (col('total_at_risk') * (col('total_at_risk') - col('total_events')))
            ).otherwise(0.0)
        )
        
        # Calculate cumulative variance
        if 'group' in variance_calc.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        variance_calc = variance_calc.withColumn(
            'cumulative_greenwood_variance',
            spark_sum('greenwood_variance_component').over(window_spec)
        )
        
        # Calculate confidence intervals
        z_score = 1.96  # For 95% confidence interval
        variance_calc = variance_calc.withColumn(
            'log_survival_se',
            sqrt(col('cumulative_greenwood_variance'))
        ).withColumn(
            'ci_lower',
            exp(log(col('km_survival')) - z_score * col('log_survival_se'))
        ).withColumn(
            'ci_upper',
            exp(log(col('km_survival')) + z_score * col('log_survival_se'))
        )
        
        return variance_calc
    
    def _compute_nelson_aalen_variance(self, na_estimates: DataFrame) -> DataFrame:
        """
        Compute variance for Nelson-Aalen confidence intervals.
        
        Args:
            na_estimates: DataFrame with Nelson-Aalen estimates
            
        Returns:
            DataFrame with variance estimates
        """
        # Variance for Nelson-Aalen: Var(H(t)) = Σ(d_i / n_i^2)
        variance_calc = na_estimates.withColumn(
            'na_variance_component',
            when(col('total_events') > 0,
                 col('total_events') / (col('total_at_risk') * col('total_at_risk'))
            ).otherwise(0.0)
        )
        
        # Calculate cumulative variance
        if 'group' in variance_calc.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        variance_calc = variance_calc.withColumn(
            'cumulative_na_variance',
            spark_sum('na_variance_component').over(window_spec)
        )
        
        # Calculate confidence intervals for cumulative hazard
        z_score = 1.96  # For 95% confidence interval
        variance_calc = variance_calc.withColumn(
            'hazard_se',
            sqrt(col('cumulative_na_variance'))
        ).withColumn(
            'hazard_ci_lower',
            col('cumulative_hazard') - z_score * col('hazard_se')
        ).withColumn(
            'hazard_ci_upper',
            col('cumulative_hazard') + z_score * col('hazard_se')
        )
        
        # Transform to survival function confidence intervals
        variance_calc = variance_calc.withColumn(
            'survival_ci_lower',
            exp(-col('hazard_ci_upper'))
        ).withColumn(
            'survival_ci_upper',
            exp(-col('hazard_ci_lower'))
        )
        
        return variance_calc
    
    def combine_estimates(self, km_estimates: DataFrame, na_estimates: DataFrame) -> DataFrame:
        """
        Combine Kaplan-Meier and Nelson-Aalen estimates for comparison.
        
        Args:
            km_estimates: DataFrame with Kaplan-Meier estimates
            na_estimates: DataFrame with Nelson-Aalen estimates
            
        Returns:
            DataFrame with combined estimates
        """
        self.logger.info("Combining Kaplan-Meier and Nelson-Aalen estimates")
        
        # Determine join columns
        join_columns = ['time_point']
        if 'group' in km_estimates.columns and 'group' in na_estimates.columns:
            join_columns.append('group')
        
        # Join the estimates
        combined = km_estimates.join(
            na_estimates.select(
                *join_columns + ['cumulative_hazard', 'na_survival', 'survival_ci_lower', 'survival_ci_upper']
            ),
            join_columns,
            'outer'
        )
        
        # Calculate differences between methods
        combined = combined.withColumn(
            'km_na_difference',
            abs(col('km_survival') - col('na_survival'))
        ).withColumn(
            'max_ci_width',
            greatest(
                col('ci_upper') - col('ci_lower'),
                col('survival_ci_upper') - col('survival_ci_lower')
            )
        )
        
        self.logger.info("Estimate combination complete")
        return combined
    
    def validate_global_statistics(self, global_stats: DataFrame, 
                                  original_df: DataFrame) -> Dict[str, Any]:
        """
        Validate that global statistics are consistent with original data.
        
        Args:
            global_stats: DataFrame with global statistics
            original_df: Original input DataFrame
            
        Returns:
            Dictionary with validation results
        """
        self.logger.info("Validating global statistics")
        
        validation_results = {}
        
        # Check total number of events
        total_events_global = global_stats.agg(spark_sum('total_events')).collect()[0][0]
        total_events_original = original_df.filter(col('event_observed') == 1).count()
        
        validation_results['events_match'] = (total_events_global == total_events_original)
        validation_results['total_events_global'] = total_events_global
        validation_results['total_events_original'] = total_events_original
        
        # Check total number of subjects
        total_subjects_global = global_stats.agg(spark_sum('total_at_risk')).collect()[0][0]
        total_subjects_original = original_df.count()
        
        # Note: total_at_risk is cumulative, so we need the maximum value
        max_at_risk = global_stats.agg(spark_max('total_at_risk')).collect()[0][0]
        
        validation_results['subjects_match'] = (max_at_risk == total_subjects_original)
        validation_results['total_subjects_global'] = max_at_risk
        validation_results['total_subjects_original'] = total_subjects_original
        
        # Check for negative survival probabilities
        negative_survival = global_stats.filter(col('survival_prob') < 0).count()
        validation_results['negative_survival_count'] = negative_survival
        validation_results['survival_valid'] = (negative_survival == 0)
        
        # Check for probabilities > 1
        invalid_survival = global_stats.filter(col('survival_prob') > 1).count()
        validation_results['invalid_survival_count'] = invalid_survival
        validation_results['survival_bounds_valid'] = (invalid_survival == 0)
        
        self.logger.info(f"Validation results: {validation_results}")
        return validation_results
    
    def export_results(self, results: DataFrame, output_path: str, 
                      format: str = 'parquet') -> None:
        """
        Export results to file.
        
        Args:
            results: DataFrame with survival analysis results
            output_path: Path to output file
            format: Output format ('parquet', 'csv', 'json')
        """
        self.logger.info(f"Exporting results to {output_path}")
        
        if format.lower() == 'parquet':
            results.coalesce(1).write.mode('overwrite').parquet(output_path)
        elif format.lower() == 'csv':
            results.coalesce(1).write.mode('overwrite').option('header', 'true').csv(output_path)
        elif format.lower() == 'json':
            results.coalesce(1).write.mode('overwrite').json(output_path)
        else:
            raise ValueError(f"Unsupported output format: {format}")
        
        self.logger.info("Results export complete")
    
    def get_summary_statistics(self, results: DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics from survival analysis results.
        
        Args:
            results: DataFrame with survival analysis results
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {}
        
        # Overall statistics
        summary['total_time_points'] = results.count()
        
        # Survival statistics
        if 'km_survival' in results.columns:
            min_survival = results.agg({'km_survival': 'min'}).collect()[0][0]
            max_survival = results.agg({'km_survival': 'max'}).collect()[0][0]
            final_survival = results.orderBy(col('time_point').desc()).first()['km_survival']
            
            summary['min_survival_probability'] = min_survival
            summary['max_survival_probability'] = max_survival
            summary['final_survival_probability'] = final_survival
        
        # Group statistics if stratified
        if 'group' in results.columns:
            groups = results.select('group').distinct().collect()
            summary['num_groups'] = len(groups)
            summary['groups'] = [row['group'] for row in groups]
            
            # Survival by group
            group_survival = results.groupBy('group').agg(
                spark_sum('total_events').alias('total_events'),
                spark_max('km_survival').alias('final_survival')
            ).collect()
            
            summary['group_statistics'] = {}
            for row in group_survival:
                summary['group_statistics'][row['group']] = {
                    'total_events': row['total_events'],
                    'final_survival': row['final_survival']
                }
        
        return summary