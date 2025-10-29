#!/usr/bin/env python3
"""
Brewing Consistency Analysis Script

This script analyzes brewing consistency from weekly data exports to calculate:
- Weekly consistency metrics
- Consistency per yield
- Daily patterns
- Trends within the analyzed period

Design: Batch processes all CSV files in the data folder, creating a report for each

Target time: 30.0 seconds
Acceptable range: ±2 seconds (28.0 - 32.0 seconds)
Filter: Only 'Tectonic Blend 2024' recipes
Outlier protection: IQR method
"""

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

def create_results_folder(df, parent_folder=None):
    """
    Create a results folder named with the date range of the analyzed data.
    
    Args:
        df: DataFrame with 'Log time (UTC)' column
        parent_folder: Optional parent folder path to create subfolder in
    
    Returns:
        str: Path to the created folder
    """
    # Get the date range from the data
    min_date = df['Log time (UTC)'].min()
    max_date = df['Log time (UTC)'].max()
    
    # Format dates for folder name
    start_date_str = min_date.strftime('%Y-%m-%d')
    end_date_str = max_date.strftime('%Y-%m-%d')
    
    # Create folder name - for single week data, show the week range
    if start_date_str == end_date_str:
        folder_name = f"tectonic_analysis_{start_date_str}"
    else:
        # For week-long data, show the week span more clearly
        start_week = min_date.strftime('%Y-W%U')  # Week number format
        end_week = max_date.strftime('%Y-W%U')
        if start_week == end_week:
            folder_name = f"tectonic_analysis_week_{start_week}_{start_date_str}_to_{end_date_str}"
        else:
            folder_name = f"tectonic_analysis_{start_date_str}_to_{end_date_str}"
    
    # If parent folder is provided, create subfolder inside it
    if parent_folder:
        folder_path = os.path.join(parent_folder, folder_name)
    else:
        folder_path = folder_name
    
    # Create the folder if it doesn't exist
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created results folder: {folder_path}")
    else:
        print(f"Using existing results folder: {folder_path}")
    
    return folder_path

def remove_outliers(df, column, method='iqr'):
    """
    Remove outliers from a column using specified method.
    
    Args:
        df: DataFrame
        column: Column name to check for outliers
        method: 'iqr' for interquartile range method
    
    Returns:
        DataFrame with outliers removed
    """
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Count outliers before removal
        outliers_count = len(df[(df[column] < lower_bound) | (df[column] > upper_bound)])
        total_count = len(df)
        
        print(f"Outlier detection for {column}:")
        print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
        print(f"  Lower bound: {lower_bound:.2f}, Upper bound: {upper_bound:.2f}")
        print(f"  Outliers removed: {outliers_count} out of {total_count} ({outliers_count/total_count*100:.2f}%)")
        
        # Remove outliers
        df_clean = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()
        return df_clean
    
    return df

def load_and_clean_data(file_path):
    """Load and clean the brewing data from CSV file."""
    print(f"Loading data from {file_path}...")
    
    # Load the CSV file
    df = pd.read_csv(file_path)
    
    # Filter for only 'Tectonic Blend 2024' recipes
    print(f"Filtering for 'Tectonic Blend 2024' recipes...")
    initial_count = len(df)
    df = df[df['Recipe'] == 'Tectonic Blend 2024'].copy()
    filtered_count = len(df)
    print(f"Records after filtering: {filtered_count} out of {initial_count} ({filtered_count/initial_count*100:.2f}%)")
    
    # Clean the Time column - extract numeric values from "XX.X SECOND" format
    df['Time_clean'] = df['Time'].str.extract(r'(\d+\.?\d*)').astype(float)
    
    # Convert Log time to datetime
    df['Log time (UTC)'] = pd.to_datetime(df['Log time (UTC)'])
    
    # Add week number for weekly analysis
    df['Week'] = df['Log time (UTC)'].dt.isocalendar().week
    df['Year'] = df['Log time (UTC)'].dt.year
    df['Week_Year'] = df['Year'].astype(str) + '-W' + df['Week'].astype(str).str.zfill(2)
    
    # Filter out rows with missing time data
    df = df.dropna(subset=['Time_clean'])
    
    print(f"Records with valid time data: {len(df)}")
    
    # Remove outliers from Time_clean
    df = remove_outliers(df, 'Time_clean')
    
    print(f"Final dataset after outlier removal: {len(df)} records")
    return df

def calculate_consistency_metrics(df, target_time=30, acceptable_range=2):
    """Calculate consistency metrics for the dataset."""
    
    # Define acceptable range
    min_acceptable = target_time - acceptable_range
    max_acceptable = target_time + acceptable_range
    
    # Calculate basic statistics
    total_brews = len(df)
    within_range = len(df[(df['Time_clean'] >= min_acceptable) & (df['Time_clean'] <= max_acceptable)])
    consistency_rate = (within_range / total_brews) * 100
    
    # Calculate deviations from target
    df['Deviation_from_target'] = df['Time_clean'] - target_time
    df['Within_range'] = (df['Time_clean'] >= min_acceptable) & (df['Time_clean'] <= max_acceptable)
    
    return {
        'total_brews': total_brews,
        'within_range': within_range,
        'consistency_rate': consistency_rate,
        'min_acceptable': min_acceptable,
        'max_acceptable': max_acceptable,
        'target_time': target_time
    }

def analyze_weekly_consistency(df):
    """Analyze consistency trends by week."""
    print("\n=== WEEKLY CONSISTENCY ANALYSIS ===")
    
    # Check data span
    data_span_days = (df['Log time (UTC)'].max() - df['Log time (UTC)'].min()).days + 1
    print(f"Data spans {data_span_days} day(s)")
    
    # Group by week and calculate statistics
    weekly_groups = df.groupby('Week_Year')
    weekly_stats = []
    
    for week, group in weekly_groups:
        if len(group) >= 3:  # Only include weeks with at least 3 brews for meaningful stats
            # Remove outliers for each week
            group_clean = remove_outliers(group, 'Time_clean')
            
            if len(group_clean) > 0:
                brew_count = len(group_clean)
                avg_time = group_clean['Time_clean'].mean()
                std_dev = group_clean['Time_clean'].std()
                within_range_count = group_clean['Within_range'].sum()
                consistency_rate = (within_range_count / brew_count * 100) if brew_count > 0 else 0
                
                weekly_stats.append({
                    'Week_Year': week,
                    'Brew_Count': brew_count,
                    'Avg_Time': avg_time,
                    'Std_Dev': std_dev,
                    'Within_Range_Count': within_range_count,
                    'Consistency_Rate': consistency_rate
                })
    
    weekly_stats_df = pd.DataFrame(weekly_stats)
    weekly_stats_df = weekly_stats_df.sort_values('Week_Year')
    
    if len(weekly_stats_df) > 0:
        if len(weekly_stats_df) == 1:
            # Single week analysis
            week_data = weekly_stats_df.iloc[0]
            print(f"Single week analysis for {week_data['Week_Year']}")
            print(f"Week consistency rate: {week_data['Consistency_Rate']:.2f}%")
            print(f"Brews in week: {week_data['Brew_Count']:.0f}")
            print(f"Average time: {week_data['Avg_Time']:.2f}s (±{week_data['Std_Dev']:.2f}s)")
        else:
            # Multi-week analysis
            print(f"Analysis covers {len(weekly_stats_df)} weeks")
            print(f"Overall weekly consistency rate: {weekly_stats_df['Consistency_Rate'].mean():.2f}%")
            print(f"Best week: {weekly_stats_df.loc[weekly_stats_df['Consistency_Rate'].idxmax(), 'Week_Year']} ({weekly_stats_df['Consistency_Rate'].max():.2f}%)")
            print(f"Worst week: {weekly_stats_df.loc[weekly_stats_df['Consistency_Rate'].idxmin(), 'Week_Year']} ({weekly_stats_df['Consistency_Rate'].min():.2f}%)")
    else:
        print("No weekly data available after outlier removal")
    
    return weekly_stats_df

def analyze_yield_consistency(df):
    """Analyze consistency by yield."""
    print("\n=== YIELD CONSISTENCY ANALYSIS ===")
    
    # Group by yield weight and calculate statistics
    yield_groups = df.groupby('Yield')
    yield_stats = []
    
    for yield_value, group in yield_groups:
        if len(group) >= 3:  # Only include yield with at least 3 brews
            # Remove outliers for each yield
            group_clean = remove_outliers(group, 'Time_clean')
            
            if len(group_clean) > 0:
                brew_count = len(group_clean)
                avg_time = group_clean['Time_clean'].mean()
                std_dev = group_clean['Time_clean'].std()
                within_range_count = group_clean['Within_range'].sum()
                consistency_rate = (within_range_count / brew_count * 100) if brew_count > 0 else 0
                
                yield_stats.append({
                    'Yield': yield_value,
                    'Brew_Count': brew_count,
                    'Avg_Time': avg_time,
                    'Std_Dev': std_dev,
                    'Within_Range_Count': within_range_count,
                    'Consistency_Rate': consistency_rate
                })
    
    yield_stats_df = pd.DataFrame(yield_stats)
    yield_stats_df = yield_stats_df.sort_values('Consistency_Rate', ascending=False)
    
    if len(yield_stats_df) > 0:
        print(f"Number of different yields: {len(yield_stats_df)}")
        print(f"Average consistency across all yields: {yield_stats_df['Consistency_Rate'].mean():.2f}%")
    else:
        print("No yield data available after outlier removal")
    
    return yield_stats_df

def identify_patterns(df):
    """Identify patterns in brewing consistency."""
    print("\n=== PATTERN ANALYSIS ===")
    
    # Day of week patterns
    df['Day_of_Week'] = df['Log time (UTC)'].dt.day_name()
    daily_groups = df.groupby('Day_of_Week')
    daily_stats = []
    
    for day, group in daily_groups:
        if len(group) >= 3:  # Only include days with at least 3 brews
            # Remove outliers for each day
            group_clean = remove_outliers(group, 'Time_clean')
            
            if len(group_clean) > 0:
                brew_count = len(group_clean)
                avg_time = group_clean['Time_clean'].mean()
                std_dev = group_clean['Time_clean'].std()
                within_range_count = group_clean['Within_range'].sum()
                consistency_rate = (within_range_count / brew_count * 100) if brew_count > 0 else 0
                
                daily_stats.append({
                    'Day_of_Week': day,
                    'Brew_Count': brew_count,
                    'Avg_Time': avg_time,
                    'Std_Dev': std_dev,
                    'Within_Range_Count': within_range_count,
                    'Consistency_Rate': consistency_rate
                })
    
    daily_stats_df = pd.DataFrame(daily_stats)
    
    # Grouphead patterns
    grouphead_groups = df.groupby('Grouphead')
    grouphead_stats = []
    
    for grouphead, group in grouphead_groups:
        if len(group) >= 3:  # Only include groupheads with at least 3 brews
            # Remove outliers for each grouphead
            group_clean = remove_outliers(group, 'Time_clean')
            
            if len(group_clean) > 0:
                brew_count = len(group_clean)
                avg_time = group_clean['Time_clean'].mean()
                std_dev = group_clean['Time_clean'].std()
                within_range_count = group_clean['Within_range'].sum()
                consistency_rate = (within_range_count / brew_count * 100) if brew_count > 0 else 0
                
                grouphead_stats.append({
                    'Grouphead': grouphead,
                    'Brew_Count': brew_count,
                    'Avg_Time': avg_time,
                    'Std_Dev': std_dev,
                    'Within_Range_Count': within_range_count,
                    'Consistency_Rate': consistency_rate
                })
    
    grouphead_stats_df = pd.DataFrame(grouphead_stats)  
    
    return {
        'daily': daily_stats_df,
        'grouphead': grouphead_stats_df
    }

def create_visualizations(df, weekly_stats, yield_stats, pattern_stats, results_folder):
    """Create visualizations for the analysis."""
    print("\n=== CREATING VISUALIZATIONS ===")
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Tectonic Blend 2024 - Brewing Consistency Analysis', fontsize=16, fontweight='bold')
    
    # 1. Time distribution histogram
    axes[0, 0].hist(df['Time_clean'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(x=30, color='red', linestyle='--', label='Target (30.0s)')
    axes[0, 0].axvline(x=28, color='orange', linestyle=':', label='Min Acceptable (28.0s)')
    axes[0, 0].axvline(x=32, color='orange', linestyle=':', label='Max Acceptable (32.0s)')
    axes[0, 0].set_xlabel('Brew Time (seconds)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Brew Times (Outliers Removed)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Weekly consistency trend
    if len(weekly_stats) > 0:
        weekly_stats.set_index('Week_Year')['Consistency_Rate'].plot(kind='line', ax=axes[0, 1], marker='o', color='green')
        axes[0, 1].set_xlabel('Week')
        axes[0, 1].set_ylabel('Consistency Rate (%)')
        axes[0, 1].set_title('Weekly Consistency Rate')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].tick_params(axis='x', rotation=45)
    else:
        axes[0, 1].text(0.5, 0.5, 'No weekly data available', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Weekly Consistency Rate')
    
    # 3. Yield consistency histogram - sorted by weight
    # Count yields and sort by numeric weight value
    yield_counts = df['Yield'].value_counts()
    
    # Extract numeric values for sorting (handles both numeric and string formats like "36.5 G")
    def extract_numeric(yield_val):
        # Try direct conversion first
        numeric_val = pd.to_numeric(yield_val, errors='coerce')
        if pd.notna(numeric_val):
            return numeric_val
        # If that fails, try extracting numeric from string
        import re
        match = re.search(r'(\d+\.?\d*)', str(yield_val))
        return float(match.group(1)) if match else 0.0
    
    # Create a mapping of numeric values to original yield labels
    yield_with_numeric = [(extract_numeric(y), y, yield_counts[y]) for y in yield_counts.index]
    # Filter to only include yields between 35.0g and 37.0g
    yield_with_numeric = [y for y in yield_with_numeric if 35.0 <= y[0] <= 37.0]
    yield_with_numeric.sort(key=lambda x: x[0])  # Sort by numeric value
    
    # Create sorted series
    sorted_yields = [y[1] for y in yield_with_numeric]
    sorted_counts = [y[2] for y in yield_with_numeric]
    yield_counts_final = pd.Series(sorted_counts, index=sorted_yields)
    
    yield_counts_final.plot(kind='bar', ax=axes[1, 0], color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Yield (G)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Yields (35.0g - 37.0g, Sorted by Weight)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. Daily consistency pattern
    if len(pattern_stats['daily']) > 0:
        # Order days properly
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_ordered = pattern_stats['daily'].copy()
        daily_ordered['Day_of_Week'] = pd.Categorical(daily_ordered['Day_of_Week'], categories=day_order, ordered=True)
        daily_ordered = daily_ordered.sort_values('Day_of_Week')
        
        daily_ordered.plot(kind='bar', x='Day_of_Week', y='Consistency_Rate', ax=axes[1, 1], color='lightgreen')
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Consistency Rate (%)')
        axes[1, 1].set_title('Consistency Rate by Day of Week')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
    else:
        axes[1, 1].text(0.5, 0.5, 'No daily data available', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Consistency Rate by Day of Week')
    
    plt.tight_layout()
    plot_path = os.path.join(results_folder, 'tectonic_blend_consistency_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved as '{plot_path}'")

# Removed: create_readme_file - per-folder README generation is no longer needed

def process_single_file(csv_path, parent_folder):
    """Process a single CSV file and generate its report."""
    print(f"\n{'='*70}")
    print(f"Processing: {csv_path}")
    print(f"{'='*70}")
    
    # Load and clean data
    try:
        df = load_and_clean_data(csv_path)
        
        if len(df) == 0:
            print(f"⚠️  No data available after filtering and outlier removal for {csv_path}. Skipping.")
            return False
        
        # Create results subfolder within parent folder
        results_folder = create_results_folder(df, parent_folder=parent_folder)
        
        # Calculate overall metrics
        metrics = calculate_consistency_metrics(df)
        
        # Perform analyses
        weekly_stats = analyze_weekly_consistency(df)
        yield_stats = analyze_yield_consistency(df)
        pattern_stats = identify_patterns(df)
        
        # Generate visualizations
        create_visualizations(df, weekly_stats, yield_stats, pattern_stats, results_folder)
        
        # Written report generation removed
        
        # Per-folder README creation removed
        
        # Save detailed results to CSV files
        if len(weekly_stats) > 0:
            weekly_stats.to_csv(os.path.join(results_folder, 'tectonic_weekly_consistency_results.csv'), index=False)
        if len(yield_stats) > 0:
            yield_stats.to_csv(os.path.join(results_folder, 'tectonic_yield_consistency_results.csv'), index=False)
        # Hourly pattern CSV export removed
        if len(pattern_stats['daily']) > 0:
            pattern_stats['daily'].to_csv(os.path.join(results_folder, 'tectonic_daily_patterns.csv'), index=False)
        if len(pattern_stats['grouphead']) > 0:
            pattern_stats['grouphead'].to_csv(os.path.join(results_folder, 'tectonic_grouphead_patterns.csv'), index=False)
        
        print(f"\n✓ Successfully completed analysis for {csv_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error processing {csv_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function to run consistency analysis on all CSV files in data folder."""
    print("="*70)
    print("Tectonic Blend 2024 - Batch Brewing Consistency Analysis")
    print("="*70)
    
    # Create main batch results folder with timestamp
    batch_folder_name = f"tectonic_batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not os.path.exists(batch_folder_name):
        os.makedirs(batch_folder_name)
        print(f"\nCreated batch results folder: {batch_folder_name}\n")
    
    # Find all CSV files in data folder (excluding old folder)
    data_folder = 'data'
    csv_files = []
    if os.path.exists(data_folder):
        for file in os.listdir(data_folder):
            if file.endswith('.csv') and os.path.isfile(os.path.join(data_folder, file)):
                csv_files.append(os.path.join(data_folder, file))
    
    if not csv_files:
        print("❌ No CSV files found in the data folder.")
        return
    
    # Sort CSV files by name for consistent processing order
    csv_files.sort()
    
    print(f"Found {len(csv_files)} CSV file(s) to process:\n")
    for csv_file in csv_files:
        print(f"  - {csv_file}")
    print()
    
    # Process each CSV file
    successful = 0
    failed = 0
    
    for csv_file in csv_files:
        success = process_single_file(csv_file, batch_folder_name)
        if success:
            successful += 1
        else:
            failed += 1
    
    # Batch README generation removed
    
    # Summary
    print(f"\n{'='*70}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*70}")
    print(f"Total files processed: {len(csv_files)}")
    print(f"✓ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"\nAll results saved in: {batch_folder_name}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
