import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the customer dataset from the specified CSV file path.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded DataFrame.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If file is empty or cannot be parsed.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file at '{filepath}' was not found.")
        
    try:
        df = pd.read_csv(filepath)
        if df.empty:
            raise ValueError(f"Error: The dataset at '{filepath}' is empty.")
        return df
    except pd.errors.EmptyDataError:
        raise ValueError(f"Error: File '{filepath}' is empty or invalid.")
    except Exception as e:
        raise ValueError(f"Error loading CSV file: {str(e)}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Performs data cleaning check (missing values) and prints summary statistics.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    print("\n" + "="*50)
    print(" DATA QUALITY CHECK ")
    print("="*50)
    
    # Check shape
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Check for missing values
    missing_vals = df.isnull().sum()
    print("\nMissing values per column:")
    for col, count in missing_vals.items():
        print(f"  - {col}: {count}")
        
    # Check data types
    print("\nColumn Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")
        
    # Print basic summary statistics
    print("\nSummary Statistics:")
    print(df.describe().T)
    print("="*50 + "\n")
    
    # We will return the df (if there were missing values, we could dropna() or fillna(), 
    # but the Mall_Customers dataset is clean with 0 missing values by default)
    cleaned_df = df.copy()
    
    # Rename columns to standard simple names for ease of access if needed, 
    # but we will keep original names or map them nicely. 
    # We'll map them to simpler names to avoid column naming issues.
    column_mapping = {
        'CustomerID': 'customer_id',
        'Gender': 'gender',
        'Age': 'age',
        'Annual Income (k$)': 'annual_income',
        'Spending Score (1-100)': 'spending_score'
    }
    
    # Rename columns that exist in the map
    cleaned_df = cleaned_df.rename(columns=column_mapping)
    print("Columns renamed for convenience: ", list(cleaned_df.columns))
    
    return cleaned_df

def scale_features(df: pd.DataFrame, features: list) -> tuple:
    """Scales selected numerical features using StandardScaler.
    
    Args:
        df (pd.DataFrame): Dataframe containing the features.
        features (list): List of column names to scale.
        
    Returns:
        tuple: (scaled_features_array, scaler_object)
    """
    for feature in features:
        if feature not in df.columns:
            raise KeyError(f"Feature '{feature}' not found in the DataFrame. Available: {list(df.columns)}")
            
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[features])
    return scaled_data, scaler
