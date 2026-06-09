# Customer Segmentation System using K-Means Clustering

### SkillCraft Technology - Machine Learning Internship (Task 2)
An end-to-end unsupervised machine learning project built in Python to perform customer segmentation for a retail store using **K-Means Clustering**. This project analyzes customer demographic and purchasing profiles to group them into distinct, actionable buyer personas.

---

## 📌 Project Overview
In retail, understanding customer segments is key to creating customized sales approaches. This project develops a customer segmentation model to group mall customers based on their annual income and spending score. By identifying these clusters, business units can design targeted campaigns, allocate budgets effectively, and increase overall client engagement.

---

## 🎯 Problem Statement
A retail store wants to segment its customer base to optimize its marketing strategies. Currently, the store targets all customers with generic campaigns, resulting in low conversion rates and inefficient marketing expenditure. The objective is to identify homogeneous groups of customers based on their annual income and historical spending patterns, allowing for custom marketing strategies for each segment.

---

## 📊 Dataset Description
The model utilizes the **Mall Customers Dataset** (200 records), containing:
*   `CustomerID`: Unique integer ID.
*   `Gender`: Customer gender (`Male` / `Female`).
*   `Age`: Customer age in years.
*   `Annual Income (k$)`: Annual income of the customer in thousands of dollars.
*   `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and purchase history.

---

## 🛠️ Technologies Used
*   **Programming Language**: Python 3.14+
*   **Data Manipulation**: Pandas, NumPy
*   **Data Visualization**: Matplotlib, Seaborn
*   **Machine Learning**: Scikit-Learn

---

## 📂 Project Structure
```
SCT_ML_2/
│
├── dataset/
│   ├── Mall_Customers.csv                # Raw customer data
│   └── Customer_Segment_Insights.csv    # Computed cluster profile statistics
│
├── notebooks/
│   └── Customer_Segmentation.ipynb       # Interactive Jupyter walkthrough
│
├── src/
│   ├── data_preprocessing.py             # Data loading, cleaning, and scaling
│   ├── clustering.py                     # K-Means training & profile extraction
│   └── visualization.py                  # High-DPI Seaborn plotting code
│
├── screenshots/                          # Saved plots and charts
│   ├── age_distribution.png
│   ├── annual_income_distribution.png
│   ├── spending_score_distribution.png
│   ├── correlation_heatmap.png
│   ├── elbow_method.png
│   └── customer_clusters.png
│
├── requirements.txt                      # Project package dependencies
├── run_pipeline.py                       # Main script to run project end-to-end
├── README.md                             # Comprehensive documentation
└── .gitignore                            # Cache and environment ignore paths
```

---

## ⚙️ Installation & Usage Guide

### 1. Clone or Copy the Repository
Navigate to the project directory:
```bash
cd "Customer Segmentation/SCT_ML_2"
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
Install all required libraries using the package manager:
```bash
pip install -r requirements.txt
```

### 4. Run the Complete ML Pipeline
Execute the pipeline to download data, run K-Means, display logs, and output figures into the `screenshots/` directory:
```bash
python run_pipeline.py
```

### 5. Open the Jupyter Notebook
To explore the analysis step-by-step with visualizations, start Jupyter:
```bash
jupyter notebook notebooks/Customer_Segmentation.ipynb
```

---

## 🧠 Methodology

1.  **Data Acquisition & Ingestion**:
    *   Dataset is fetched directly from public sources and stored locally in the `dataset/` directory.
2.  **Data Quality & Cleaning**:
    *   Checked for missing values (0 missing values present).
    *   Analyzed data distributions and basic statistics.
    *   Standardized column names for ease of programmatic access.
3.  **Exploratory Data Analysis (EDA)**:
    *   Created visual charts for distributions (`Age`, `Annual Income`, `Spending Score`).
    *   Generated a correlation heatmap to analyze relationships (noting a moderate negative correlation between Age and Spending Score).
4.  **Feature Standardization**:
    *   Applied standard scaling (`StandardScaler`) on the clustering variables (`Annual Income` and `Spending Score`) to bring them to a uniform scale before computing distance.
5.  **Hyperparameter Tuning (Elbow Method)**:
    *   Calculated Within-Cluster Sum of Squares (WCSS) for K values between 1 and 10.
    *   Identified the optimal elbow point where the slope becomes linear (optimal $K=5$).
6.  **K-Means Clustering**:
    *   Trained the model with $K=5$, initializing centroids using `'k-means++'`.
    *   Assigned cluster labels to customers and mapped original-space centroids.
7.  **Cluster Profiling & Insights**:
    *   Grouped cluster instances to compute statistical means.
    *   Mapped clusters to distinct buyer personas and marketing actions.

---

## 🏆 Results and Insights

The Elbow Method identified **5 optimal segments**. Below are their profile details:

| Cluster ID | Segment Name | Customer Count (%) | Avg. Age | Avg. Income | Avg. Spend Score | Gender Split (F/M) | Marketing Strategy |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Standard (Average Class)** | 81 (40.5%) | 42.7 yrs | \$55.3k | 49.5 / 100 | 59% / 41% | Generic campaigns, seasonal catalog discounts, value bundles. |
| **1** | **Elite / Target Group** | 39 (19.5%) | 32.7 yrs | \$86.5k | 82.1 / 100 | 54% / 46% | VIP rewards, exclusive product releases, premium brand loyalty programs. |
| **2** | **Spendthrift (Careless)** | 22 (11.0%) | 25.3 yrs | \$25.7k | 79.4 / 100 | 59% / 41% | Flash sales, social media discount campaigns, impulse buy triggers. |
| **3** | **Sensible / Careful** | 35 (17.5%) | 41.1 yrs | \$88.2k | 17.1 / 100 | 46% / 54% | Quality-based premium value offers, personalized engagement emails, cash-backs. |
| **4** | **Conservative (Frugal)** | 23 (11.5%) | 45.2 yrs | \$26.3k | 20.9 / 100 | 61% / 39% | Basic loyalty rewards, essential household discounts, budget bundles. |

### 📈 Visual Summaries (Sample output filenames in `screenshots/`)
-   `elbow_method.png`: Shows the steep curve drop flattening out at $K=5$.
-   `customer_clusters.png`: Visualizes clusters separated by income and spending, displaying 5 clear customer clusters with marked centroids ($*$).
-   `correlation_heatmap.png`: Summarizes linear feature dependencies.

---

## 🚀 Future Enhancements
*   **Multi-Dimensional Clustering**: Incorporate `Age` and `Gender` (e.g., encoding gender numerically) directly into the clustering features to create 3D/4D customer segments.
*   **Algorithm Comparison**: Implement and compare K-Means with **Hierarchical Clustering (Agglomerative)** and **DBSCAN** (Density-Based Spatial Clustering) to evaluate cluster silhouettes and density shapes.
*   **Dynamic Dashboard**: Build a Streamlit or Flask web application to let retail executives interactively upload customer CSV data and visualize segment distributions dynamically.
*   **Predictive Classifier**: Build a supervised classifier (e.g., Random Forest) trained on these cluster labels to automatically classify new store walk-ins based on their intake information.
