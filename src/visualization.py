import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Apply professional design theme
def set_aesthetic_theme():
    """Applies a custom, premium aesthetic theme to all plots."""
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8F9FA",
        "grid.color": "#E9ECEF",
        "font.family": "sans-serif",
        "text.color": "#212529",
        "axes.labelcolor": "#495057",
        "xtick.color": "#495057",
        "ytick.color": "#495057",
    })
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300

def plot_distributions(df: pd.DataFrame, save_dir: str):
    """Plots and saves distributions for Age, Annual Income, and Spending Score.
    
    Args:
        df (pd.DataFrame): The customer DataFrame.
        save_dir (str): Directory where plots will be saved.
    """
    set_aesthetic_theme()
    os.makedirs(save_dir, exist_ok=True)
    
    features = [
        ('age', 'Age Distribution', '#4E79A7'),
        ('annual_income', 'Annual Income Distribution (k$)', '#59A14F'),
        ('spending_score', 'Spending Score Distribution (1-100)', '#E15759')
    ]
    
    for col, label, color in features:
        plt.figure(figsize=(8, 5))
        # Plot histogram with smooth kernel density estimate
        sns.histplot(df[col], kde=True, color=color, edgecolor='white', linewidth=1.2, bins=15)
        
        plt.title(f"Customer {label}", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel(label, fontsize=11, labelpad=10)
        plt.ylabel("Frequency / Count", fontsize=11, labelpad=10)
        plt.tight_layout()
        
        filepath = os.path.join(save_dir, f"{col}_distribution.png")
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filepath}")

def plot_correlation_heatmap(df: pd.DataFrame, save_dir: str):
    """Plots and saves the correlation heatmap of numeric columns.
    
    Args:
        df (pd.DataFrame): The customer DataFrame.
        save_dir (str): Directory where plots will be saved.
    """
    set_aesthetic_theme()
    os.makedirs(save_dir, exist_ok=True)
    
    # Select numeric columns for correlation
    numeric_df = df[['age', 'annual_income', 'spending_score']]
    corr_matrix = numeric_df.corr()
    
    plt.figure(figsize=(7, 6))
    
    # Custom coolwarm diverging color palette
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    # Mask to show only the lower triangle (optional, but looks cleaner)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, annot=True, fmt=".2f", square=True, 
                linewidths=.8, cbar_kws={"shrink": .7}, annot_kws={"size": 11, "weight": "semibold"})
    
    plt.title("Correlation Heatmap of Customer Metrics", fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=15, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, "correlation_heatmap.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")

def plot_elbow(k_range: range, wcss: list, save_dir: str):
    """Plots and saves the Elbow Method chart.
    
    Args:
        k_range (range): Range of k values.
        wcss (list): Within-cluster sum of squares list.
        save_dir (str): Directory where plots will be saved.
    """
    set_aesthetic_theme()
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    
    # Plot WCSS values
    plt.plot(k_range, wcss, color='#1A5F7A', linewidth=2.5, marker='o', 
             markersize=8, markerfacecolor='#F273E6', markeredgecolor='white', markeredgewidth=1.5)
    
    # Highlight the elbow point (typically K=5)
    elbow_k = 5
    if elbow_k in k_range:
        idx = list(k_range).index(elbow_k)
        plt.annotate('Optimal Elbow Point (K=5)', 
                     xy=(elbow_k, wcss[idx]), 
                     xytext=(elbow_k + 1.2, wcss[idx] + (max(wcss) - min(wcss)) * 0.1),
                     arrowprops=dict(arrowstyle="->", color='#F273E6', lw=2, connectionstyle="arc3,rad=-0.2"),
                     fontsize=10, fontweight='bold', color='#1A5F7A')
                     
    plt.title("The Elbow Method for Optimal K Selection", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Clusters (K)", fontsize=11, labelpad=10)
    plt.ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=11, labelpad=10)
    plt.xticks(k_range)
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, "elbow_method.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")

def plot_clusters(df_labeled: pd.DataFrame, scaled_data: np.ndarray, trained_kmeans, save_dir: str):
    """Plots and saves the customer clusters scatter plot.
    
    Args:
        df_labeled (pd.DataFrame): DataFrame containing the cluster label column.
        scaled_data (np.ndarray): Scaled features used for training.
        trained_kmeans (KMeans): The fitted KMeans model.
        save_dir (str): Directory where plots will be saved.
    """
    set_aesthetic_theme()
    os.makedirs(save_dir, exist_ok=True)
    
    n_clusters = trained_kmeans.n_clusters
    
    # Custom premium palette
    colors = ['#FF5A5F', '#007A87', '#FFB400', '#8B5CF6', '#10B981', '#EC4899']
    if n_clusters > len(colors):
        palette = sns.color_palette("husl", n_clusters)
    else:
        palette = colors[:n_clusters]
        
    plt.figure(figsize=(10, 7.5))
    
    # Plot each cluster scatter points
    for cluster_id in range(n_clusters):
        cluster_data = df_labeled[df_labeled['cluster'] == cluster_id]
        
        # Determine labels for legend based on typical segment profiles
        mean_inc = cluster_data['annual_income'].mean()
        mean_spd = cluster_data['spending_score'].mean()
        
        # Categorize
        if mean_inc > 70 and mean_spd > 70:
            label = "Elite / Target (High Income, High Spend)"
        elif mean_inc > 70 and mean_spd <= 40:
            label = "Sensible (High Income, Low Spend)"
        elif mean_inc <= 40 and mean_spd > 70:
            label = "Spendthrift (Low Income, High Spend)"
        elif mean_inc <= 40 and mean_spd <= 40:
            label = "Conservative (Low Income, Low Spend)"
        else:
            label = "Standard (Average Income, Average Spend)"
            
        plt.scatter(
            cluster_data['annual_income'], 
            cluster_data['spending_score'], 
            s=70, 
            color=palette[cluster_id], 
            label=f"Cluster {cluster_id}: {label}", 
            alpha=0.8, 
            edgecolor='white', 
            linewidth=0.5
        )
        
    # Get cluster centers in the original feature space
    # (Since we scaled the data, we must inverse-transform the centers)
    # The scaled features were: ['annual_income', 'spending_score']
    # Let's rebuild a scaler on those features to inverse-transform the centroids
    from sklearn.preprocessing import StandardScaler
    orig_scaler = StandardScaler()
    orig_scaler.fit(df_labeled[['annual_income', 'spending_score']])
    centroids_orig = orig_scaler.inverse_transform(trained_kmeans.cluster_centers_)
    
    # Plot centroids
    plt.scatter(
        centroids_orig[:, 0], 
        centroids_orig[:, 1], 
        s=250, 
        color='#2D3748', 
        marker='*', 
        edgecolor='white', 
        linewidth=1.5, 
        label='Centroids (Segment Prototypes)'
    )
    
    # Annotate centroids with cluster ID
    for idx, (cx, cy) in enumerate(centroids_orig):
        plt.annotate(
            str(idx), 
            xy=(cx, cy), 
            xytext=(0, 0), 
            textcoords='offset points', 
            ha='center', 
            va='center',
            color='white', 
            fontsize=10, 
            fontweight='bold'
        )
        
    plt.title("Customer Segments (K-Means Clustering)", fontsize=15, fontweight='bold', pad=15)
    plt.xlabel("Annual Income (k$)", fontsize=11, labelpad=10)
    plt.ylabel("Spending Score (1-100)", fontsize=11, labelpad=10)
    
    # Put legend outside or nicely fit
    plt.legend(frameon=True, facecolor='#F8F9FA', edgecolor='#E2E8F0', fontsize=9, loc='best')
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, "customer_clusters.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")
