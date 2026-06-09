import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

def calculate_wcss(scaled_data: np.ndarray, max_k: int = 10, random_state: int = 42) -> list:
    """Calculates Within-Cluster Sum of Squares (WCSS) for a range of k values (Elbow Method).
    
    Args:
        scaled_data (np.ndarray): Scaled features matrix.
        max_k (int): Maximum value of k to try.
        random_state (int): Seed for reproducibility.
        
    Returns:
        list: List of WCSS values for each k from 1 to max_k.
    """
    wcss = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=random_state, n_init=10)
        kmeans.fit(scaled_data)
        wcss.append(kmeans.inertia_)
    return wcss

def train_kmeans(df: pd.DataFrame, scaled_data: np.ndarray, n_clusters: int, random_state: int = 42) -> tuple:
    """Trains the final KMeans model and assigns cluster labels to the DataFrame.
    
    Args:
        df (pd.DataFrame): The original (or cleaned) DataFrame.
        scaled_data (np.ndarray): Scaled feature matrix used for training.
        n_clusters (int): Number of clusters to use.
        random_state (int): Seed for reproducibility.
        
    Returns:
        tuple: (DataFrame with labels assigned, trained KMeans model)
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(scaled_data)
    
    df_with_labels = df.copy()
    df_with_labels['cluster'] = labels
    
    return df_with_labels, kmeans

def generate_insights(df: pd.DataFrame, cluster_col: str = 'cluster') -> pd.DataFrame:
    """Generates detailed profile and statistical insights for each customer segment.
    
    Args:
        df (pd.DataFrame): DataFrame containing clusters and original features (age, annual_income, spending_score, gender).
        cluster_col (str): Name of the cluster label column.
        
    Returns:
        pd.DataFrame: A summarized DataFrame showing mean statistics per cluster.
    """
    # Calculate numeric means per cluster
    numeric_cols = ['age', 'annual_income', 'spending_score']
    cluster_profiles = df.groupby(cluster_col)[numeric_cols].mean().reset_index()
    
    # Calculate counts and percentage of customers in each cluster
    cluster_counts = df.groupby(cluster_col).size().reset_index(name='customer_count')
    total_customers = len(df)
    cluster_counts['percentage'] = (cluster_counts['customer_count'] / total_customers) * 100
    
    # Merge statistics
    insights = pd.merge(cluster_profiles, cluster_counts, on=cluster_col)
    
    # Add gender split calculations
    gender_split = df.groupby([cluster_col, 'gender']).size().unstack(fill_value=0)
    gender_pct = gender_split.div(gender_split.sum(axis=1), axis=0) * 100
    gender_pct.columns = [f'gender_{c.lower()}_pct' for c in gender_pct.columns]
    
    insights = pd.merge(insights, gender_pct, on=cluster_col)
    
    # Assign human-readable cluster profiles based on centroids
    # This assumes we cluster on annual_income and spending_score. 
    # Standard 5-cluster characteristics for Mall Customers:
    # 1. Low Income, High Spend -> Careless / Spendthrift
    # 2. High Income, High Spend -> Target Group / Elite
    # 3. High Income, Low Spend -> Sensible / Careful
    # 4. Low Income, Low Spend -> Conservative / Frugal
    # 5. Average Income, Average Spend -> Standard / Average
    
    profiles = []
    for idx, row in insights.iterrows():
        inc = row['annual_income']
        spd = row['spending_score']
        
        # Categorize
        if inc > 70 and spd > 70:
            profile_name = "High Income, High Spending (Target / Elite)"
            marketing_strategy = "Exclusive product launches, premium loyalty programs, direct VIP marketing."
        elif inc > 70 and spd <= 40:
            profile_name = "High Income, Low Spending (Sensible / Careful)"
            marketing_strategy = "Targeted promotions, value propositions, feedback surveys to understand low engagement."
        elif inc <= 40 and spd > 70:
            profile_name = "Low Income, High Spending (Careless / Spendthrift)"
            marketing_strategy = "Frequent alerts on discount deals, impulse-buy campaigns, flash sales."
        elif inc <= 40 and spd <= 40:
            profile_name = "Low Income, Low Spending (Conservative / Frugal)"
            marketing_strategy = "Budget-friendly bundles, essential-goods discounts, basic loyalty rewards."
        else:
            profile_name = "Average Income, Average Spending (Standard / Middle Class)"
            marketing_strategy = "General newsletters, seasonal sales alerts, moderately priced bundles."
            
        profiles.append({
            cluster_col: row[cluster_col],
            'segment_profile': profile_name,
            'marketing_strategy': marketing_strategy
        })
        
    profiles_df = pd.DataFrame(profiles)
    insights = pd.merge(insights, profiles_df, on=cluster_col)
    
    # Sort by cluster ID for clean viewing
    insights = insights.sort_values(by=cluster_col).reset_index(drop=True)
    return insights
