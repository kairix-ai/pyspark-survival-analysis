"""
Basic Usage Example for PySpark Survival Analysis

This example demonstrates how to use the distributed survival analysis package
for basic Kaplan-Meier and Nelson-Aalen estimation.
"""

import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import rand, when
import sys
import os

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from pyspark_survival import SurvivalAnalysis


def create_sample_data(spark, n_subjects=10000):
    """
    Create sample survival data for demonstration.
    
    Args:
        spark: PySpark SparkSession
        n_subjects: Number of subjects to generate
        
    Returns:
        DataFrame with survival data
    """
    print(f"Creating sample data with {n_subjects} subjects...")
    
    # Generate random survival data
    data = []
    for i in range(n_subjects):
        # Generate random group (treatment vs control)
        group = 'treatment' if i % 2 == 0 else 'control'
        
        # Generate duration with some subjects having events and others censored
        # Treatment group has better survival (longer durations)
        if group == 'treatment':
            duration = abs(int(rand() * 100 + 20))  # 20-120 days
        else:
            duration = abs(int(rand() * 80 + 10))   # 10-90 days
        
        # Generate event indicator (1 = event, 0 = censored)
        # Higher event rate in control group
        if group == 'treatment':
            event_prob = 0.3
        else:
            event_prob = 0.5
        
        event_observed = 1 if rand() < event_prob else 0
        
        data.append((f'subject_{i}', group, float(duration), int(event_observed)))
    
    # Create DataFrame
    schema = ['id', 'group', 'duration', 'event_observed']
    df = spark.createDataFrame(data, schema)
    
    print(f"Sample data created with {df.count()} records")
    df.show(10)
    
    return df


def basic_kaplan_meier_example(spark, df):
    """
    Demonstrate basic Kaplan-Meier estimation.
    
    Args:
        spark: PySpark SparkSession
        df: Input DataFrame with survival data
    """
    print("\n" + "="*50)
    print("BASIC KAPLAN-MEIER EXAMPLE")
    print("="*50)
    
    # Initialize survival analysis
    sa = SurvivalAnalysis(spark)
    
    # Overall Kaplan-Meier analysis
    print("\n1. Overall Kaplan-Meier Analysis")
    print("-" * 40)
    
    km_results = sa.kaplan_meier(df)
    print("Kaplan-Meier results:")
    km_results.show(10)
    
    # Get median survival
    median_survival = sa.get_median_survival(km_results)
    print(f"\nMedian survival: {median_survival}")
    
    # Export results
    sa.export_results(km_results, "results/km_overall", format="csv")
    print("Results exported to results/km_overall.csv")
    
    return km_results


def stratified_kaplan_meier_example(spark, df):
    """
    Demonstrate stratified Kaplan-Meier analysis by group.
    
    Args:
        spark: PySpark SparkSession
        df: Input DataFrame with survival data
    """
    print("\n" + "="*50)
    print("STRATIFIED KAPLAN-MEIER EXAMPLE")
    print("="*50)
    
    # Initialize survival analysis
    sa = SurvivalAnalysis(spark)
    
    # Stratified analysis by group
    print("\n2. Stratified Kaplan-Meier Analysis by Group")
    print("-" * 50)
    
    km_stratified = sa.kaplan_meier(df, group_col='group')
    print("Stratified Kaplan-Meier results:")
    km_stratified.show(10)
    
    # Get median survival by group
    median_survival_by_group = sa.get_median_survival(km_stratified)
    print(f"\nMedian survival by group: {median_survival_by_group}")
    
    # Compare groups
    print("\n3. Group Comparison")
    print("-" * 25)
    
    group_comparison = sa.compare_groups(df, group_col='group', estimator='kaplan_meier')
    print("Group comparison results:")
    group_comparison.show()
    
    # Export stratified results
    sa.export_results(km_stratified, "results/km_stratified", format="csv")
    print("Stratified results exported to results/km_stratified.csv")
    
    return km_stratified


def nelson_aalen_example(spark, df):
    """
    Demonstrate Nelson-Aalen estimation.
    
    Args:
        spark: PySpark SparkSession
        df: Input DataFrame with survival data
    """
    print("\n" + "="*50)
    print("NELSON-AALEN EXAMPLE")
    print("="*50)
    
    # Initialize survival analysis
    sa = SurvivalAnalysis(spark)
    
    # Nelson-Aalen analysis
    print("\n4. Nelson-Aalen Analysis")
    print("-" * 30)
    
    na_results = sa.nelson_aalen(df)
    print("Nelson-Aalen results:")
    na_results.show(10)
    
    # Get median survival from Nelson-Aalen
    median_survival_na = sa.get_median_survival(na_results, estimator='nelson_aalen')
    print(f"\nMedian survival (Nelson-Aalen): {median_survival_na}")
    
    # Export results
    sa.export_results(na_results, "results/na_overall", format="csv")
    print("Results exported to results/na_overall.csv")
    
    return na_results


def combined_estimators_example(spark, df):
    """
    Demonstrate using both estimators together.
    
    Args:
        spark: PySpark SparkSession
        df: Input DataFrame with survival data
    """
    print("\n" + "="*50)
    print("COMBINED ESTIMATORS EXAMPLE")
    print("="*50)
    
    # Initialize survival analysis
    sa = SurvivalAnalysis(spark)
    
    # Fit both estimators
    print("\n5. Fitting Both Estimators")
    print("-" * 35)
    
    results = sa.fit_estimators(df, estimators=['kaplan_meier', 'nelson_aalen'])
    
    print("Available results:")
    for estimator_name in results.keys():
        print(f"  - {estimator_name}")
    
    # Compare the two methods
    if 'combined' in results:
        print("\n6. Comparing Estimators")
        print("-" * 30)
        
        combined_results = results['combined']
        print("Combined comparison results:")
        combined_results.select('time_point', 'km_survival', 'na_survival', 'km_na_difference').show(10)
    
    return results


def prediction_example(spark, results):
    """
    Demonstrate survival prediction at specific time points.
    
    Args:
        spark: PySpark SparkSession
        results: DataFrame with survival analysis results
    """
    print("\n" + "="*50)
    print("SURVIVAL PREDICTION EXAMPLE")
    print("="*50)
    
    # Initialize survival analysis
    sa = SurvivalAnalysis(spark)
    
    # Predict survival at specific time points
    time_points = [10, 20, 30, 50, 75, 100]
    print(f"\n7. Predicting survival at time points: {time_points}")
    print("-" * 55)
    
    predictions = sa.predict_survival(results['kaplan_meier'], time_points, estimator='kaplan_meier')
    print("Survival probability predictions:")
    predictions.show()
    
    return predictions


def main():
    """
    Main function to run all examples.
    """
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Initialize Spark session
    print("Initializing Spark session...")
    spark = SparkSession.builder \
        .appName("PySparkSurvivalAnalysisExample") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    try:
        # Create sample data
        df = create_sample_data(spark, n_subjects=10000)
        
        # Run examples
        km_results = basic_kaplan_meier_example(spark, df)
        km_stratified = stratified_kaplan_meier_example(spark, df)
        na_results = nelson_aalen_example(spark, df)
        combined_results = combined_estimators_example(spark, df)
        predictions = prediction_example(spark, combined_results)
        
        # Generate summary report
        print("\n" + "="*50)
        print("SUMMARY REPORT")
        print("="*50)
        
        sa = SurvivalAnalysis(spark)
        summary = sa.generate_summary_report(km_stratified)
        
        print("\nAnalysis Summary:")
        print(f"  Total time points: {summary.get('total_time_points', 'N/A')}")
        print(f"  Number of groups: {summary.get('num_groups', 'N/A')}")
        print(f"  Groups analyzed: {summary.get('groups', 'N/A')}")
        
        if 'survival_statistics' in summary:
            stats = summary['survival_statistics']
            print(f"  Final survival probability: {stats.get('final_survival_probability', 'N/A'):.3f}")
            print(f"  Total events: {stats.get('total_events', 'N/A')}")
            print(f"  Initial at-risk: {stats.get('total_at_risk_initial', 'N/A')}")
        
        print("\n" + "="*50)
        print("EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\nResults have been exported to the 'results/' directory.")
        print("Check the CSV files for detailed survival analysis results.")
        
    except Exception as e:
        print(f"Error during execution: {str(e)}")
        raise
    
    finally:
        # Stop Spark session
        spark.stop()


if __name__ == "__main__":
    main()