import os
import sys
import urllib.request
import pandas as pd
import numpy as np

from src.data_preprocessing import load_data, clean_data, scale_features
from src.clustering import calculate_wcss, train_kmeans, generate_insights
from src.visualization import plot_distributions, plot_correlation_heatmap, plot_elbow, plot_clusters

DATASET_URL = "https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv"
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "Mall_Customers.csv")
SCREENSHOTS_DIR = "screenshots"

def download_dataset():
    """Downloads the Mall Customers dataset if it doesn't already exist."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    if not os.path.exists(DATASET_PATH):
        print(f"Downloading Mall Customers dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
            print(f"Dataset successfully downloaded and saved to: {DATASET_PATH}")
        except Exception as e:
            print(f"Error downloading dataset: {str(e)}")
            sys.exit(1)
    else:
        print(f"Dataset already exists at: {DATASET_PATH}")

def main():
    print("="*60)
    print(" STARTING CUSTOMER SEGMENTATION PIPELINE ")
    print("="*60)
    
    # 1. Download dataset
    download_dataset()
    
    # 2. Load and Preprocess Data
    try:
        raw_df = load_data(DATASET_PATH)
        df = clean_data(raw_df)
    except Exception as e:
        print(f"Preprocessing failed: {str(e)}")
        sys.exit(1)
        
    # Create screenshots directory
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    
    # 3. Generate Exploratory Data Visualizations
    print("Generating EDA Visualizations...")
    plot_distributions(df, SCREENSHOTS_DIR)
    plot_correlation_heatmap(df, SCREENSHOTS_DIR)
    
    # 4. Determine Optimal Clusters (Elbow Method)
    # Typically, customer segmentation uses 'annual_income' and 'spending_score'
    features_to_cluster = ['annual_income', 'spending_score']
    print(f"\nScaling features for clustering: {features_to_cluster}...")
    scaled_data, scaler = scale_features(df, features_to_cluster)
    
    print("Calculating Within-Cluster Sum of Squares (WCSS) for Elbow Method...")
    k_range = range(1, 11)
    wcss = calculate_wcss(scaled_data, max_k=10, random_state=42)
    
    # Plot and save Elbow curve
    plot_elbow(k_range, wcss, SCREENSHOTS_DIR)
    
    # 5. Train K-Means with Optimal K (K=5 is standard for this dataset)
    optimal_k = 5
    print(f"\nTraining K-Means with K={optimal_k} clusters...")
    df_labeled, kmeans_model = train_kmeans(df, scaled_data, n_clusters=optimal_k, random_state=42)
    
    # Plot and save Cluster visualization
    plot_clusters(df_labeled, scaled_data, kmeans_model, SCREENSHOTS_DIR)
    
    # 6. Generate Insights and Profile
    print("\nGenerating Customer Segment Insights...")
    insights_df = generate_insights(df_labeled)
    
    # Display insights to console nicely
    print("\n" + "="*80)
    print(" CUSTOMER SEGMENT PROFILES AND MARKETING STRATEGIES ")
    print("="*80)
    for idx, row in insights_df.iterrows():
        print(f"Cluster {row['cluster']}: {row['segment_profile']}")
        print(f"  - Count: {int(row['customer_count'])} customers ({row['percentage']:.1f}%)")
        print(f"  - Avg Age: {row['age']:.1f} years")
        print(f"  - Avg Annual Income: ${row['annual_income']:.1f}k")
        print(f"  - Avg Spending Score: {row['spending_score']:.1f}/100")
        print(f"  - Gender Split: {row['gender_female_pct']:.1f}% Female, {row['gender_male_pct']:.1f}% Male")
        print(f"  - Actionable Marketing Strategy:")
        print(f"    => {row['marketing_strategy']}")
        print("-" * 80)
        
    # Save the insights to a CSV file in the dataset folder for future reference
    insights_csv_path = os.path.join(DATASET_DIR, "Customer_Segment_Insights.csv")
    insights_df.to_csv(insights_csv_path, index=False)
    print(f"\nSaved segment profiles to: {insights_csv_path}")
    
    print("\n" + "="*60)
    print(" PIPELINE COMPLETED SUCCESSFULLY! ")
    print("="*60)

if __name__ == "__main__":
    main()
