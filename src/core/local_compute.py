"""
Local Computation Module

Handles local risk set calculations and survival statistics within partitions.
"""

import logging
from typing import Optional, Dict, Any, Tuple
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, lit, count, sum as spark_sum, when, coalesce, exp, log,
    approx_percentile, collect_list, struct
)
from pyspark.sql.window import Window
import pyspark.sql.types as T


class LocalComputer:
    """
    Handles local computation of survival statistics within partitions.
    """
    
    def __init__(self, spark_session, logger: Optional[logging.Logger] = None):
        """
        Initialize LocalComputer.
        
        Args:
            spark_session: PySpark SparkSession
            logger: Optional logger instance
        """
        self.spark = spark_session
        self.logger = logger or logging.getLogger(__name__)
        
        # Schema for local statistics
        self.local_stats_schema = T.StructType([
            T.StructField("time_point", T.DoubleType(), False),
            T.StructField("events", T.IntegerType(), False),
            T.StructField("at_risk", T.IntegerType(), False),
            T.StructField("partition_id", T.IntegerType(), False)
        ])
    
    def compute_local_risk_sets(self, df: DataFrame, 
                               duration_col: str = 'duration',
                               event_col: str = 'event_observed',
                               group_col: Optional[str] = None) -> DataFrame:
        """
        Compute local risk sets within each partition.
        
        Args:
            df: Input DataFrame (should be partitioned)
            duration_col: Name of duration column
            event_col: Name of event indicator column
            group_col: Optional group column for stratification
            
        Returns:
            DataFrame with local risk set statistics
        """
        self.logger.info("Computing local risk sets")
        
        if group_col and group_col in df.columns:
            # Stratified analysis
            local_stats = self._compute_stratified_risk_sets(df, duration_col, event_col, group_col)
        else:
            # Overall analysis
            local_stats = self._compute_overall_risk_sets(df, duration_col, event_col)
        
        self.logger.info("Local risk set computation complete")
        return local_stats
    
    def _compute_overall_risk_sets(self, df: DataFrame, 
                                  duration_col: str, 
                                  event_col: str) -> DataFrame:
        """
        Compute risk sets for overall (non-stratified) analysis.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            event_col: Name of event column
            
        Returns:
            DataFrame with local risk set statistics
        """
        # Group by time point and calculate local events and counts
        local_stats = df.groupBy(duration_col).agg(
            spark_sum(event_col).alias('events'),
            count(lit(1)).alias('total_at_time')
        ).withColumnRenamed(duration_col, 'time_point')
        
        # Calculate local at-risk counts using window function
        window_spec = Window.orderBy('time_point').rowsBetween(Window.unboundedPreceding, 0)
        
        local_stats = local_stats.withColumn(
            'local_at_risk',
            spark_sum('total_at_time').over(window_spec)
        )
        
        # Add partition information
        if 'salted_partition_key' in df.columns:
            partition_col = 'salted_partition_key'
        elif 'time_partition' in df.columns:
            partition_col = 'time_partition'
        else:
            # Create a default partition column
            df_with_partition = df.withColumn('default_partition', lit(0))
            partition_col = 'default_partition'
            local_stats = local_stats.crossJoin(
                df_with_partition.select(partition_col).distinct()
            )
        
        # Add partition ID
        local_stats = local_stats.withColumn(
            'partition_id',
            hash(partition_col) % 1000  # Convert to integer ID
        )
        
        # Filter out time points with no at-risk subjects
        local_stats = local_stats.filter(col('local_at_risk') > 0)
        
        return local_stats
    
    def _compute_stratified_risk_sets(self, df: DataFrame,
                                     duration_col: str,
                                     event_col: str,
                                     group_col: str) -> DataFrame:
        """
        Compute risk sets for stratified analysis by group.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            event_col: Name of event column
            group_col: Name of group column
            
        Returns:
            DataFrame with stratified local risk set statistics
        """
        # Group by group and time point
        local_stats = df.groupBy(group_col, duration_col).agg(
            spark_sum(event_col).alias('events'),
            count(lit(1)).alias('total_at_time')
        ).withColumnRenamed(duration_col, 'time_point')
        
        # Calculate local at-risk counts within each group
        window_spec = Window.partitionBy(group_col).orderBy('time_point')\
                           .rowsBetween(Window.unboundedPreceding, 0)
        
        local_stats = local_stats.withColumn(
            'local_at_risk',
            spark_sum('total_at_time').over(window_spec)
        )
        
        # Add partition information
        if 'salted_partition_key' in df.columns:
            partition_col = 'salted_partition_key'
        elif 'time_partition' in df.columns:
            partition_col = 'time_partition'
        else:
            partition_col = 'default_partition'
            df_with_partition = df.withColumn(partition_col, lit(0))
            local_stats = local_stats.crossJoin(
                df_with_partition.select(partition_col).distinct()
            )
        
        # Add partition ID
        local_stats = local_stats.withColumn(
            'partition_id',
            hash(concat(col(group_col), lit('_'), col(partition_col))) % 1000
        )
        
        # Filter out time points with no at-risk subjects
        local_stats = local_stats.filter(col('local_at_risk') > 0)
        
        return local_stats
    
    def compute_local_survival_probabilities(self, local_stats: DataFrame) -> DataFrame:
        """
        Compute local survival probabilities within each partition.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            
        Returns:
            DataFrame with local survival probabilities
        """
        self.logger.info("Computing local survival probabilities")
        
        # Calculate survival probability for each time point
        survival_probs = local_stats.withColumn(
            'survival_prob',
            when(col('events') > 0, 1 - (col('events') / col('local_at_risk'))).otherwise(1.0)
        ).withColumn(
            'log_survival_prob',
            when(col('events') > 0, log(col('survival_prob'))).otherwise(0.0)
        )
        
        # Calculate cumulative survival within each partition
        if 'group' in survival_probs.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group', 'partition_id')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.partitionBy('partition_id')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        survival_probs = survival_probs.withColumn(
            'cumulative_survival',
            exp(spark_sum('log_survival_prob').over(window_spec))
        )
        
        self.logger.info("Local survival probability computation complete")
        return survival_probs
    
    def compute_local_variance_components(self, local_stats: DataFrame) -> DataFrame:
        """
        Compute local variance components for confidence intervals.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            
        Returns:
            DataFrame with local variance components
        """
        self.logger.info("Computing local variance components")
        
        # Greenwood's variance formula components
        variance_components = local_stats.withColumn(
            'greenwood_component',
            when(col('events') > 0, 
                 col('events') / (col('local_at_risk') * col('local_at_risk'))
            ).otherwise(0.0)
        )
        
        # Calculate cumulative variance within each partition
        if 'group' in variance_components.columns:
            # Stratified analysis
            window_spec = Window.partitionBy('group', 'partition_id')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        else:
            # Overall analysis
            window_spec = Window.partitionBy('partition_id')\
                               .orderBy('time_point')\
                               .rowsBetween(Window.unboundedPreceding, 0)
        
        variance_components = variance_components.withColumn(
            'cumulative_variance',
            spark_sum('greenwood_component').over(window_spec)
        )
        
        self.logger.info("Local variance component computation complete")
        return variance_components
    
    def handle_ties(self, local_stats: DataFrame, method: str = 'efron') -> DataFrame:
        """
        Handle ties in event times using specified method.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            method: Tie handling method ('efron', 'breslow', 'exact')
            
        Returns:
            DataFrame with tie-adjusted statistics
        """
        self.logger.info(f"Handling ties using {method} method")
        
        if method == 'efron':
            return self._efron_tie_correction(local_stats)
        elif method == 'breslow':
            return self._breslow_tie_correction(local_stats)
        elif method == 'exact':
            return self._exact_tie_correction(local_stats)
        else:
            self.logger.warning(f"Unknown tie handling method: {method}. Using efron.")
            return self._efron_tie_correction(local_stats)
    
    def _efron_tie_correction(self, local_stats: DataFrame) -> DataFrame:
        """
        Apply Efron's tie correction method.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            
        Returns:
            DataFrame with Efron-corrected statistics
        """
        # Efron's method: average over all possible orderings of tied events
        corrected_stats = local_stats.withColumn(
            'tie_factor',
            when(col('events') > 1, 
                 (col('events') - 1) / (2 * col('local_at_risk'))
            ).otherwise(0.0)
        ).withColumn(
            'effective_at_risk',
            col('local_at_risk') - col('tie_factor')
        ).withColumn(
            'adjusted_survival_prob',
            when(col('events') > 0, 
                 1 - (col('events') / col('effective_at_risk'))
            ).otherwise(1.0)
        )
        
        return corrected_stats
    
    def _breslow_tie_correction(self, local_stats: DataFrame) -> DataFrame:
        """
        Apply Breslow's tie correction method.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            
        Returns:
            DataFrame with Breslow-corrected statistics
        """
        # Breslow's method: treat tied events as occurring simultaneously
        corrected_stats = local_stats.withColumn(
            'breslow_weight',
            when(col('events') > 1, col('events')).otherwise(1.0)
        ).withColumn(
            'adjusted_survival_prob',
            when(col('events') > 0, 
                 1 - (col('breslow_weight') / col('local_at_risk'))
            ).otherwise(1.0)
        )
        
        return corrected_stats
    
    def _exact_tie_correction(self, local_stats: DataFrame) -> DataFrame:
        """
        Apply exact tie correction method.
        
        Args:
            local_stats: DataFrame with local risk set statistics
            
        Returns:
            DataFrame with exact-corrected statistics
        """
        # Exact method: consider all possible orderings (computationally intensive)
        # For distributed computing, this is approximated
        corrected_stats = local_stats.withColumn(
            'exact_adjustment',
            when(col('events') > 1, 
                 col('events') / col('local_at_risk')
            ).otherwise(col('events') / col('local_at_risk'))
        ).withColumn(
            'adjusted_survival_prob',
            when(col('events') > 0, 1 - col('exact_adjustment')).otherwise(1.0)
        )
        
        return corrected_stats
    
    def aggregate_local_statistics(self, local_stats: DataFrame) -> DataFrame:
        """
        Aggregate local statistics across all partitions for global computation.
        
        Args:
            local_stats: DataFrame with local statistics
            
        Returns:
            DataFrame with aggregated statistics ready for global computation
        """
        self.logger.info("Aggregating local statistics across partitions")
        
        # Group by time point (and group if stratified)
        group_columns = ['time_point']
        if 'group' in local_stats.columns:
            group_columns.append('group')
        
        aggregated_stats = local_stats.groupBy(group_columns).agg(
            spark_sum('events').alias('total_events'),
            spark_sum('local_at_risk').alias('total_at_risk'),
            count('partition_id').alias('num_partitions')
        )
        
        # Calculate overall statistics
        aggregated_stats = aggregated_stats.withColumn(
            'survival_prob',
            when(col('total_events') > 0, 
                 1 - (col('total_events') / col('total_at_risk'))
            ).otherwise(1.0)
        ).withColumn(
            'log_survival_prob',
            when(col('total_events') > 0, log(col('survival_prob'))).otherwise(0.0)
        )
        
        self.logger.info("Local statistics aggregation complete")
        return aggregated_stats
    
    def get_partition_summary(self, df: DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics about the partitioning.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with partition summary
        """
        if 'salted_partition_key' in df.columns:
            partition_col = 'salted_partition_key'
        elif 'time_partition' in df.columns:
            partition_col = 'time_partition'
        else:
            return {'error': 'No partition column found'}
        
        partition_stats = df.groupBy(partition_col).count().agg(
            count(lit(1)).alias('num_partitions'),
            min('count').alias('min_partition_size'),
            max('count').alias('max_partition_size'),
            count('count').alias('avg_partition_size')
        ).collect()
        
        if partition_stats:
            stats = partition_stats[0]
            return {
                'num_partitions': stats['num_partitions'],
                'min_partition_size': stats['min_partition_size'],
                'max_partition_size': stats['max_partition_size'],
                'avg_partition_size': stats['avg_partition_size'],
                'skew_ratio': stats['max_partition_size'] / stats['min_partition_size']
            }
        else:
            return {'error': 'No partition statistics available'}