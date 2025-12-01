"""
Adaptive Partitioning Module

Handles time-based partitioning with skew detection and rebalancing.
"""

import logging
from typing import List, Optional, Tuple, Dict, Any
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, lit, rand, when, concat, lpad, hash, 
    approx_percentile, count, min as spark_min, max as spark_max
)
from pyspark.sql.window import Window
from pyspark import StorageLevel


class AdaptivePartitioner:
    """
    Handles adaptive time-based partitioning for survival analysis.
    """
    
    def __init__(self, spark_session, logger: Optional[logging.Logger] = None):
        """
        Initialize AdaptivePartitioner.
        
        Args:
            spark_session: PySpark SparkSession
            logger: Optional logger instance
        """
        self.spark = spark_session
        self.logger = logger or logging.getLogger(__name__)
        
        # Default configuration
        self.config = {
            'target_partition_size': 100000,
            'max_partitions': 100,
            'skew_threshold': 10.0,  # Ratio of largest to smallest partition
            'percentile_boundaries': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
            'salting_enabled': True,
            'salting_range': 0.1
        }
    
    def analyze_data_distribution(self, df: DataFrame, duration_col: str) -> Dict[str, Any]:
        """
        Analyze the distribution of duration values to understand skew patterns.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            
        Returns:
            Dictionary containing distribution analysis
        """
        self.logger.info("Analyzing data distribution for partitioning")
        
        # Basic statistics
        total_records = df.count()
        min_time = df.select(spark_min(duration_col)).collect()[0][0]
        max_time = df.select(spark_max(duration_col)).collect()[0][0]
        
        # Percentile analysis
        percentiles = df.select(
            approx_percentile(duration_col, self.config['percentile_boundaries']).alias('percentiles')
        ).collect()[0]['percentiles']
        
        # Event rate analysis (if event column exists)
        event_rate = None
        if 'event_observed' in df.columns:
            event_rate = df.selectExpr("avg(event_observed)").collect()[0][0]
        
        distribution_stats = {
            'total_records': total_records,
            'min_time': min_time,
            'max_time': max_time,
            'time_range': max_time - min_time,
            'percentiles': dict(zip(self.config['percentile_boundaries'], percentiles)),
            'event_rate': event_rate,
            'estimated_partitions': self._estimate_partition_count(total_records)
        }
        
        self.logger.info(f"Distribution analysis complete:")
        self.logger.info(f"  Total records: {total_records}")
        self.logger.info(f"  Time range: {min_time:.2f} to {max_time:.2f}")
        self.logger.info(f"  Estimated partitions: {distribution_stats['estimated_partitions']}")
        
        return distribution_stats
    
    def _estimate_partition_count(self, total_records: int) -> int:
        """
        Estimate optimal number of partitions based on data size.
        
        Args:
            total_records: Total number of records
            
        Returns:
            Estimated number of partitions
        """
        target_size = self.config['target_partition_size']
        max_partitions = self.config['max_partitions']
        
        estimated = max(1, min(max_partitions, total_records // target_size))
        return estimated
    
    def create_adaptive_partitions(self, df: DataFrame, duration_col: str) -> Tuple[DataFrame, List[float]]:
        """
        Create adaptive time-based partitions using percentile boundaries.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            
        Returns:
            Tuple of (partitioned DataFrame, partition boundaries)
        """
        self.logger.info("Creating adaptive time-based partitions")
        
        # Analyze data distribution
        dist_stats = self.analyze_data_distribution(df, duration_col)
        
        # Calculate adaptive boundaries
        boundaries = self._calculate_adaptive_boundaries(dist_stats)
        
        # Create partition assignment
        df_partitioned = self._assign_partitions(df, duration_col, boundaries)
        
        # Log partition statistics
        self._log_partition_stats(df_partitioned)
        
        return df_partitioned, boundaries
    
    def _calculate_adaptive_boundaries(self, dist_stats: Dict[str, Any]) -> List[float]:
        """
        Calculate adaptive partition boundaries based on data distribution.
        
        Args:
            dist_stats: Distribution statistics from analyze_data_distribution
            
        Returns:
            List of partition boundaries
        """
        percentiles = dist_stats['percentiles']
        boundaries = []
        
        # Always include min and max
        min_time = dist_stats['min_time']
        max_time = dist_stats['max_time']
        boundaries.extend([min_time, max_time])
        
        # Add percentile-based boundaries
        for p in self.config['percentile_boundaries']:
            if p < 0.95:  # Avoid too many partitions
                boundary = percentiles[p]
                if boundary not in boundaries:
                    boundaries.append(boundary)
        
        # Sort boundaries
        boundaries = sorted(list(set(boundaries)))
        
        self.logger.info(f"Created {len(boundaries)-1} adaptive partitions")
        return boundaries
    
    def _assign_partitions(self, df: DataFrame, duration_col: str, boundaries: List[float]) -> DataFrame:
        """
        Assign rows to partitions based on duration values.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            boundaries: List of partition boundaries
            
        Returns:
            DataFrame with partition assignment
        """
        # Create partition assignment expression
        partition_expr = None
        for i, boundary in enumerate(boundaries[1:], 1):
            if partition_expr is None:
                partition_expr = when(col(duration_col) <= boundary, i-1)
            else:
                partition_expr = partition_expr.when(col(duration_col) <= boundary, i-1)
        
        # Add partition column
        df_partitioned = df.withColumn('time_partition', partition_expr)
        
        # Apply salting if enabled
        if self.config['salting_enabled']:
            df_partitioned = self._apply_salting(df_partitioned, duration_col)
        
        return df_partitioned
    
    def _apply_salting(self, df: DataFrame, duration_col: str) -> DataFrame:
        """
        Apply salting technique to distribute load more evenly.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            
        Returns:
            DataFrame with salted partition keys
        """
        salting_range = self.config['salting_range']
        
        # Add random salt to duration values
        df_salted = df.withColumn(
            'salted_duration',
            col(duration_col) + (rand() * salting_range)
        )
        
        # Create salted partition key
        df_salted = df_salted.withColumn(
            'salted_partition_key',
            concat(
                lpad(col('time_partition'), 3, '0'),
                lpad(hash('salted_duration'), 6, '0')
            )
        )
        
        # Repartition by salted key
        df_repartitioned = df_salted.repartition(col('salted_partition_key'))
        
        self.logger.info("Applied salting for load balancing")
        return df_repartitioned
    
    def detect_and_rebalance_skew(self, df: DataFrame) -> DataFrame:
        """
        Detect partition skew and rebalance if necessary.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Rebalanced DataFrame if skew detected, original otherwise
        """
        self.logger.info("Detecting partition skew")
        
        # Get partition sizes
        if 'salted_partition_key' in df.columns:
            partition_col = 'salted_partition_key'
        elif 'time_partition' in df.columns:
            partition_col = 'time_partition'
        else:
            self.logger.warning("No partition column found, skipping skew detection")
            return df
        
        partition_sizes = df.groupBy(partition_col).count().collect()
        
        if not partition_sizes:
            return df
        
        sizes = [row['count'] for row in partition_sizes]
        max_size = max(sizes)
        min_size = min(sizes)
        
        skew_ratio = max_size / min_size if min_size > 0 else float('inf')
        
        self.logger.info(f"Partition skew analysis:")
        self.logger.info(f"  Max partition size: {max_size}")
        self.logger.info(f"  Min partition size: {min_size}")
        self.logger.info(f"  Skew ratio: {skew_ratio:.2f}")
        
        if skew_ratio > self.config['skew_threshold']:
            self.logger.warning(f"High skew detected (ratio: {skew_ratio:.2f}). Rebalancing...")
            return self._rebalance_partitions(df, partition_col)
        else:
            self.logger.info("Partition skew within acceptable range")
            return df
    
    def _rebalance_partitions(self, df: DataFrame, partition_col: str) -> DataFrame:
        """
        Rebalance skewed partitions using enhanced salting.
        
        Args:
            df: Input DataFrame
            partition_col: Name of partition column
            
        Returns:
            Rebalanced DataFrame
        """
        # Enhanced salting with more aggressive distribution
        df_rebalanced = df.withColumn(
            'rebalance_key',
            (col(partition_col) * 1000 + rand() * 1000).cast('int')
        ).repartition(200, col('rebalance_key'))
        
        self.logger.info("Applied enhanced rebalancing")
        return df_rebalanced
    
    def _log_partition_stats(self, df: DataFrame):
        """
        Log statistics about partition distribution.
        
        Args:
            df: Partitioned DataFrame
        """
        if 'salted_partition_key' in df.columns:
            partition_col = 'salted_partition_key'
        elif 'time_partition' in df.columns:
            partition_col = 'time_partition'
        else:
            return
        
        partition_stats = df.groupBy(partition_col).count().agg(
            count(lit(1)).alias('num_partitions'),
            count('count').alias('total_partitions'),
            min('count').alias('min_size'),
            max('count').alias('max_size'),
            count('count').alias('avg_size')
        ).collect()
        
        if partition_stats:
            stats = partition_stats[0]
            self.logger.info(f"Partition statistics:")
            self.logger.info(f"  Number of partitions: {stats['num_partitions']}")
            self.logger.info(f"  Min partition size: {stats['min_size']}")
            self.logger.info(f"  Max partition size: {stats['max_size']}")
    
    def optimize_for_survival_analysis(self, df: DataFrame, duration_col: str) -> DataFrame:
        """
        Optimize DataFrame partitioning specifically for survival analysis.
        
        Args:
            df: Input DataFrame
            duration_col: Name of duration column
            
        Returns:
            Optimized DataFrame for survival analysis
        """
        self.logger.info("Optimizing partitioning for survival analysis")
        
        # Create adaptive partitions
        df_partitioned, boundaries = self.create_adaptive_partitions(df, duration_col)
        
        # Detect and rebalance skew
        df_optimized = self.detect_and_rebalance_skew(df_partitioned)
        
        # Sort within partitions for better performance
        sort_columns = [duration_col]
        if 'id' in df_optimized.columns:
            sort_columns.append('id')
        
        df_optimized = df_optimized.sortWithinPartitions(*sort_columns)
        
        # Cache the optimized DataFrame
        df_optimized.persist(StorageLevel.MEMORY_AND_DISK_SER)
        
        self.logger.info("Partitioning optimization complete")
        return df_optimized