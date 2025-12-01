"""
Result Distribution Module

Handles broadcasting of results and confidence interval calculations.
"""

import logging
from typing import Optional, Dict, Any, List
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, lit, exp, log, broadcast, collect_list, struct, 
    when, coalesce, sqrt, greatest, least
)
from pyspark.sql.window import Window
import pyspark.sql.types as T


class ResultDistributor:
    """
    Handles result distribution and confidence interval calculations.
    """
    
    def __init__(self, spark_session, logger: Optional[logging.Logger] = None):
        """
        Initialize ResultDistributor.
        
        Args:
            spark_session: PySpark SparkSession
            logger: Optional logger instance
        """
        self.spark = spark_session
        self.logger = logger or logging.getLogger(__name__)
        
        # Configuration
        self.config = {
            'confidence_level': 0.95,
            'z_score': 1.96,  # For 95% confidence interval
            'min_at_risk_for_ci': 5
        }
    
    def broadcast_global_results(self, global_results: DataFrame) -> DataFrame:
        """
        Broadcast global results to all partitions for local calculations.
        
        Args:
            global_results: DataFrame with global survival estimates
            
        Returns:
            Broadcasted DataFrame
        """
        self.logger.info("Broadcasting global results to partitions")
        
        # Cache the global results for broadcast
        global_results_cache = global_results.cache()
        
        # Broadcast to all workers
        broadcasted_results = broadcast(global_results_cache)
        
        self.logger.info("Global results broadcast complete")
        return broadcasted_results
    
    def calculate_local_confidence_intervals(self, local_stats: DataFrame, 
                                           global_results: DataFrame) -> DataFrame:
        """
        Calculate confidence intervals using global results and local variance.
        
        Args:
            local_stats: DataFrame with local statistics
            global_results: DataFrame with global survival estimates
            
        Returns:
            DataFrame with confidence intervals
        """
        self.logger.info("Calculating local confidence intervals")
        
        # Broadcast global results
        broadcasted_results = self.broadcast_global_results(global_results)
        
        # Join local stats with global results
        join_columns = ['time_point']
        if 'group' in local_stats.columns and 'group' in broadcasted_results.columns:
            join_columns.append('group')
        
        local_with_global = local_stats.join(
            broadcasted_results.select(
                *join_columns + ['km_survival', 'cumulative_greenwood_variance']
            ),
            join_columns,
            'left'
        )
        
        # Calculate confidence intervals using Greenwood's variance
        ci_calc = local_with_global.withColumn(
            'local_variance',
            when(col('total_events') > 0,
                 col('total_events') / (col('total_at_risk') * (col('total_at_risk') - col('total_events')))
            ).otherwise(0.0)
        ).withColumn(
            'cumulative_local_variance',
            spark_sum('local_variance').over(
                Window.partitionBy('partition_id').orderBy('time_point')
                     .rowsBetween(Window.unboundedPreceding, 0)
            )
        ).withColumn(
            'total_variance',
            col('cumulative_greenwood_variance') + col('cumulative_local_variance')
        ).withColumn(
            'se_log_survival',
            sqrt(col('total_variance'))
        ).withColumn(
            'ci_lower_local',
            exp(log(col('km_survival')) - self.config['z_score'] * col('se_log_survival'))
        ).withColumn(
            'ci_upper_local',
            exp(log(col('km_survival')) + self.config['z_score'] * col('se_log_survival'))
        )
        
        self.logger.info("Local confidence interval calculation complete")
        return ci_calc
    
    def calculate_stratified_confidence_intervals(self, stratified_results: DataFrame) -> DataFrame:
        """
        Calculate confidence intervals for stratified analysis.
        
        Args:
            stratified_results: DataFrame with stratified survival estimates
            
        Returns:
            DataFrame with stratified confidence intervals
        """
        self.logger.info("Calculating stratified confidence intervals")
        
        # Calculate group-specific confidence intervals
        ci_calc = stratified_results.withColumn(
            'group_variance',
            when(col('total_events') > 0,
                 col('total_events') / (col('total_at_risk') * (col('total_at_risk') - col('total_events')))
            ).otherwise(0.0)
        )
        
        # Calculate cumulative variance within each group
        window_spec = Window.partitionBy('group').orderBy('time_point')\
                           .rowsBetween(Window.unboundedPreceding, 0)
        
        ci_calc = ci_calc.withColumn(
            'cumulative_group_variance',
            spark_sum('group_variance').over(window_spec)
        ).withColumn(
            'se_log_survival_group',
            sqrt(col('cumulative_group_variance'))
        ).withColumn(
            'ci_lower_group',
            exp(log(col('km_survival')) - self.config['z_score'] * col('se_log_survival_group'))
        ).withColumn(
            'ci_upper_group',
            exp(log(col('km_survival')) + self.config['z_score'] * col('se_log_survival_group'))
        )
        
        self.logger.info("Stratified confidence interval calculation complete")
        return ci_calc
    
    def calculate_bootstrap_confidence_intervals(self, results: DataFrame, 
                                               bootstrap_samples: int = 100) -> DataFrame:
        """
        Calculate bootstrap confidence intervals for survival estimates.
        
        Args:
            results: DataFrame with survival estimates
            bootstrap_samples: Number of bootstrap samples
            
        Returns:
            DataFrame with bootstrap confidence intervals
        """
        self.logger.info(f"Calculating bootstrap confidence intervals with {bootstrap_samples} samples")
        
        # This is a simplified bootstrap implementation
        # In practice, you would implement proper bootstrap sampling
        
        bootstrap_results = []
        
        for i in range(bootstrap_samples):
            # Sample with replacement (simplified - would need original data)
            sample_result = results.withColumn('bootstrap_sample', lit(i))
            bootstrap_results.append(sample_result)
        
        # Combine all bootstrap samples
        all_bootstrap = bootstrap_results[0]
        for sample in bootstrap_results[1:]:
            all_bootstrap = all_bootstrap.union(sample)
        
        # Calculate percentile confidence intervals
        bootstrap_ci = all_bootstrap.groupBy('time_point', 'group' if 'group' in results.columns else None).agg(
            expr('percentile(km_survival, 0.025)').alias('bootstrap_ci_lower'),
            expr('percentile(km_survival, 0.975)').alias('bootstrap_ci_upper')
        )
        
        # Join back with original results
        final_results = results.join(bootstrap_ci, ['time_point'] + (['group'] if 'group' in results.columns else []), 'left')
        
        self.logger.info("Bootstrap confidence interval calculation complete")
        return final_results
    
    def calculate_median_survival(self, results: DataFrame) -> DataFrame:
        """
        Calculate median survival times with confidence intervals.
        
        Args:
            results: DataFrame with survival estimates
            
        Returns:
            DataFrame with median survival information
        """
        self.logger.info("Calculating median survival times")
        
        # Find median survival for each group
        if 'group' in results.columns:
            # Stratified analysis
            median_survival = results.filter(col('km_survival') <= 0.5)\
                                   .groupBy('group')\
                                   .agg(
                                       col('time_point').alias('median_survival'),
                                       col('km_survival').alias('survival_at_median')
                                   )
            
            # Join back with full results
            results_with_median = results.join(
                median_survival.select('group', 'median_survival', 'survival_at_median'),
                'group',
                'left'
            )
        else:
            # Overall analysis
            median_row = results.filter(col('km_survival') <= 0.5)\
                              .orderBy(col('km_survival').desc())\
                              .first()
            
            if median_row:
                median_survival = lit(median_row['time_point'])
                survival_at_median = lit(median_row['km_survival'])
            else:
                median_survival = lit(None)
                survival_at_median = lit(None)
            
            results_with_median = results.withColumn('median_survival', median_survival)\
                                        .withColumn('survival_at_median', survival_at_median)
        
        self.logger.info("Median survival calculation complete")
        return results_with_median
    
    def calculate_hazard_rates(self, results: DataFrame) -> DataFrame:
        """
        Calculate instantaneous hazard rates from survival estimates.
        
        Args:
            results: DataFrame with survival estimates
            
        Returns:
            DataFrame with hazard rate estimates
        """
        self.logger.info("Calculating hazard rates")
        
        # Calculate hazard rates using difference in survival probabilities
        if 'group' in results.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group').orderBy('time_point')\
                               .rowsBetween(-1, 0)
        else:
            # Overall analysis
            window_spec = Window.orderBy('time_point').rowsBetween(-1, 0)
        
        hazard_calc = results.withColumn(
            'prev_survival',
            lag('km_survival', 1).over(window_spec)
        ).withColumn(
            'hazard_rate',
            when(col('prev_survival').isNotNull(),
                 (col('prev_survival') - col('km_survival')) / col('prev_survival')
            ).otherwise(0.0)
        ).withColumn(
            'cumulative_hazard',
            -log(col('km_survival'))
        )
        
        self.logger.info("Hazard rate calculation complete")
        return hazard_calc
    
    def generate_summary_report(self, results: DataFrame) -> Dict[str, Any]:
        """
        Generate a comprehensive summary report of survival analysis results.
        
        Args:
            results: DataFrame with survival analysis results
            
        Returns:
            Dictionary with summary report
        """
        self.logger.info("Generating summary report")
        
        summary = {}
        
        # Basic statistics
        summary['total_time_points'] = results.count()
        
        # Survival statistics
        if 'km_survival' in results.columns:
            # Overall survival
            min_survival = results.agg({'km_survival': 'min'}).collect()[0][0]
            max_survival = results.agg({'km_survival': 'max'}).collect()[0][0]
            final_survival = results.orderBy(col('time_point').desc()).first()['km_survival']
            
            summary['survival_statistics'] = {
                'minimum_survival_probability': min_survival,
                'maximum_survival_probability': max_survival,
                'final_survival_probability': final_survival,
                'total_events': results.agg(spark_sum('total_events')).collect()[0][0],
                'total_at_risk_initial': results.agg(spark_max('total_at_risk')).collect()[0][0]
            }
            
            # Median survival
            median_row = results.filter(col('km_survival') <= 0.5)\
                               .orderBy(col('km_survival').desc())\
                               .first()
            
            if median_row:
                summary['survival_statistics']['median_survival_time'] = median_row['time_point']
                summary['survival_statistics']['survival_at_median'] = median_row['km_survival']
            else:
                summary['survival_statistics']['median_survival_time'] = None
                summary['survival_statistics']['survival_at_median'] = None
        
        # Group comparisons if stratified
        if 'group' in results.columns:
            groups = results.select('group').distinct().collect()
            summary['num_groups'] = len(groups)
            summary['groups'] = [row['group'] for row in groups]
            
            # Group-specific statistics
            group_stats = results.groupBy('group').agg(
                spark_sum('total_events').alias('total_events'),
                spark_max('total_at_risk').alias('initial_at_risk'),
                spark_max('km_survival').alias('final_survival')
            ).collect()
            
            summary['group_statistics'] = {}
            for row in group_stats:
                group_name = row['group']
                summary['group_statistics'][group_name] = {
                    'total_events': row['total_events'],
                    'initial_at_risk': row['initial_at_risk'],
                    'final_survival_probability': row['final_survival'],
                    'event_rate': row['total_events'] / row['initial_at_risk']
                }
        
        # Confidence interval statistics
        if 'ci_lower' in results.columns and 'ci_upper' in results.columns:
            ci_stats = results.agg(
                avg(col('ci_upper') - col('ci_lower')).alias('average_ci_width'),
                max(col('ci_upper') - col('ci_lower')).alias('max_ci_width'),
                min(col('ci_upper') - col('ci_lower')).alias('min_ci_width')
            ).collect()[0]
            
            summary['confidence_interval_statistics'] = {
                'average_width': ci_stats['average_ci_width'],
                'maximum_width': ci_stats['max_ci_width'],
                'minimum_width': ci_stats['min_ci_width']
            }
        
        # Data quality metrics
        summary['data_quality'] = {
            'missing_survival_estimates': results.filter(col('km_survival').isNull()).count(),
            'negative_survival_estimates': results.filter(col('km_survival') < 0).count(),
            'estimates_exceeding_one': results.filter(col('km_survival') > 1).count()
        }
        
        self.logger.info("Summary report generation complete")
        return summary
    
    def export_detailed_results(self, results: DataFrame, output_path: str, 
                               format: str = 'parquet', include_ci: bool = True) -> None:
        """
        Export detailed results with all calculated statistics.
        
        Args:
            results: DataFrame with detailed results
            output_path: Path to output file
            format: Output format ('parquet', 'csv', 'json')
            include_ci: Whether to include confidence intervals
        """
        self.logger.info(f"Exporting detailed results to {output_path}")
        
        # Select relevant columns for export
        export_columns = ['time_point', 'km_survival', 'total_events', 'total_at_risk']
        
        if 'group' in results.columns:
            export_columns.append('group')
        
        if include_ci and 'ci_lower' in results.columns:
            export_columns.extend(['ci_lower', 'ci_upper'])
        
        if 'median_survival' in results.columns:
            export_columns.append('median_survival')
        
        if 'hazard_rate' in results.columns:
            export_columns.append('hazard_rate')
        
        # Select and export
        export_df = results.select(*export_columns)
        
        if format.lower() == 'parquet':
            export_df.coalesce(1).write.mode('overwrite').parquet(output_path)
        elif format.lower() == 'csv':
            export_df.coalesce(1).write.mode('overwrite').option('header', 'true').csv(output_path)
        elif format.lower() == 'json':
            export_df.coalesce(1).write.mode('overwrite').json(output_path)
        else:
            raise ValueError(f"Unsupported output format: {format}")
        
        self.logger.info("Detailed results export complete")