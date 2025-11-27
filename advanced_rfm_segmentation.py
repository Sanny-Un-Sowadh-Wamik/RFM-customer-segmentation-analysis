"""
================================================================================
ADVANCED CUSTOMER SEGMENTATION WITH RFM ANALYSIS
================================================================================
A comprehensive customer segmentation project featuring:
- Data cleaning & preprocessing
- Advanced feature engineering
- Multiple scoring approaches (quintile, decile, weighted)
- Multiple clustering algorithms (K-Means, Agglomerative, GMM, DBSCAN, HDBSCAN)
- Cluster validation & optimization
- Dimensionality reduction visualization (PCA, UMAP)
- Predictive churn modeling
- Business actionable insights
================================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Machine Learning
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from scipy import stats

# Advanced clustering
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except:
    HDBSCAN_AVAILABLE = False

try:
    import umap
    UMAP_AVAILABLE = True
except:
    UMAP_AVAILABLE = False

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("="*80)
print("ADVANCED CUSTOMER SEGMENTATION WITH RFM ANALYSIS")
print("="*80)

# =============================================================================
# SECTION 1: DATA LOADING & INITIAL EXPLORATION
# =============================================================================
print("\n" + "="*80)
print("SECTION 1: DATA LOADING & INITIAL EXPLORATION")
print("="*80)

df_raw = pd.read_excel('/mnt/user-data/uploads/Online_Retail.csv')
print(f"\n📊 Raw Dataset Shape: {df_raw.shape}")
print(f"📅 Date Range: {df_raw['InvoiceDate'].min()} to {df_raw['InvoiceDate'].max()}")
print(f"👥 Unique Customers: {df_raw['CustomerID'].nunique()}")
print(f"🛒 Unique Invoices: {df_raw['InvoiceNo'].nunique()}")
print(f"📦 Unique Products: {df_raw['StockCode'].nunique()}")
print(f"🌍 Countries: {df_raw['Country'].nunique()}")

# =============================================================================
# SECTION 2: DATA CLEANING & PREPROCESSING
# =============================================================================
print("\n" + "="*80)
print("SECTION 2: DATA CLEANING & PREPROCESSING")
print("="*80)

df = df_raw.copy()
initial_rows = len(df)

# 2.1 Remove missing CustomerID
df = df[df['CustomerID'].notna()]
print(f"\n✅ After removing null CustomerID: {len(df):,} rows ({initial_rows - len(df):,} removed)")

# 2.2 Handle returns (negative quantities marked with 'C' prefix in InvoiceNo)
df['IsReturn'] = df['InvoiceNo'].astype(str).str.startswith('C')
returns_count = df['IsReturn'].sum()
print(f"📦 Return transactions identified: {returns_count:,}")

# Create separate return analysis
returns_df = df[df['IsReturn']].copy()
df_clean = df[~df['IsReturn']].copy()
print(f"✅ After separating returns: {len(df_clean):,} purchase transactions")

# 2.3 Remove zero/negative quantities and prices (data errors)
df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
print(f"✅ After removing invalid qty/price: {len(df_clean):,} rows")

# 2.4 Remove duplicates
before_dedup = len(df_clean)
df_clean = df_clean.drop_duplicates()
print(f"✅ After removing duplicates: {len(df_clean):,} rows ({before_dedup - len(df_clean)} removed)")

# 2.5 Calculate total amount per transaction line
df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']

# 2.6 Outlier detection and handling using IQR method
def detect_outliers_iqr(data, column, threshold=3):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR
    return (data[column] < lower) | (data[column] > upper)

# Identify extreme outliers
outlier_mask = detect_outliers_iqr(df_clean, 'TotalAmount', threshold=3)
outliers_count = outlier_mask.sum()
print(f"⚠️  Extreme outliers identified: {outliers_count:,} ({outliers_count/len(df_clean)*100:.2f}%)")

# Keep outliers flagged but don't remove (might be high-value customers)
df_clean['IsOutlier'] = outlier_mask

# Final clean dataset stats
print(f"\n📊 Final Clean Dataset: {len(df_clean):,} rows")
print(f"👥 Customers retained: {df_clean['CustomerID'].nunique():,}")

# =============================================================================
# SECTION 3: BASIC RFM CALCULATION
# =============================================================================
print("\n" + "="*80)
print("SECTION 3: BASIC RFM CALCULATION")
print("="*80)

# Reference date (day after last transaction)
reference_date = df_clean['InvoiceDate'].max() + timedelta(days=1)
print(f"\n📅 Reference Date for Recency: {reference_date}")

# Calculate basic RFM at customer level
rfm = df_clean.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',  # Frequency (unique orders)
    'TotalAmount': 'sum'  # Monetary (total spend)
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

print(f"\n📊 RFM Summary Statistics:")
print(rfm[['Recency', 'Frequency', 'Monetary']].describe().round(2).to_string())

# =============================================================================
# SECTION 4: ADVANCED FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*80)
print("SECTION 4: ADVANCED FEATURE ENGINEERING")
print("="*80)

# 4.1 Customer-level aggregations
customer_features = df_clean.groupby('CustomerID').agg({
    'InvoiceDate': ['min', 'max', 'count'],
    'InvoiceNo': 'nunique',
    'TotalAmount': ['sum', 'mean', 'std', 'min', 'max'],
    'Quantity': ['sum', 'mean'],
    'StockCode': 'nunique',
    'Country': 'first',
    'IsOutlier': 'sum'
}).reset_index()

customer_features.columns = ['_'.join(col).strip('_') for col in customer_features.columns]
customer_features.columns = ['CustomerID', 'FirstPurchase', 'LastPurchase', 'TotalTransactionLines',
                             'TotalOrders', 'TotalSpend', 'AvgOrderValue', 'StdOrderValue',
                             'MinOrderValue', 'MaxOrderValue', 'TotalQuantity', 'AvgQuantity',
                             'UniqueProducts', 'Country', 'OutlierTransactions']

# 4.2 Tenure (days since first purchase)
customer_features['Tenure'] = (reference_date - customer_features['FirstPurchase']).dt.days

# 4.3 Customer Lifetime (active period)
customer_features['ActivePeriod'] = (customer_features['LastPurchase'] - customer_features['FirstPurchase']).dt.days

# 4.4 Purchase Frequency Rate (orders per active month)
customer_features['PurchaseFrequencyRate'] = customer_features['TotalOrders'] / np.maximum(customer_features['ActivePeriod'] / 30, 1)

# 4.5 Average Items per Order
customer_features['AvgItemsPerOrder'] = customer_features['TotalQuantity'] / customer_features['TotalOrders']

# 4.6 Product Diversity Score (unique products / total items)
customer_features['ProductDiversity'] = customer_features['UniqueProducts'] / customer_features['TotalQuantity']

# 4.7 Is Repeat Customer
customer_features['IsRepeatCustomer'] = (customer_features['TotalOrders'] > 1).astype(int)

# 4.8 Coefficient of Variation (spending consistency)
customer_features['SpendingConsistency'] = customer_features['StdOrderValue'].fillna(0) / np.maximum(customer_features['AvgOrderValue'], 0.01)

# 4.9 Merge with basic RFM
rfm_advanced = rfm.merge(customer_features[['CustomerID', 'Tenure', 'ActivePeriod', 
                                             'AvgOrderValue', 'TotalQuantity', 'UniqueProducts',
                                             'PurchaseFrequencyRate', 'AvgItemsPerOrder',
                                             'ProductDiversity', 'IsRepeatCustomer', 
                                             'SpendingConsistency', 'Country']], on='CustomerID')

# 4.10 Purchase Interval Analysis (for customers with multiple orders)
def calculate_purchase_intervals(group):
    dates = group.sort_values()
    if len(dates) > 1:
        intervals = dates.diff().dt.days.dropna()
        return pd.Series({
            'AvgPurchaseInterval': intervals.mean(),
            'StdPurchaseInterval': intervals.std() if len(intervals) > 1 else 0,
            'MinPurchaseInterval': intervals.min(),
            'MaxPurchaseInterval': intervals.max()
        })
    return pd.Series({
        'AvgPurchaseInterval': np.nan,
        'StdPurchaseInterval': np.nan,
        'MinPurchaseInterval': np.nan,
        'MaxPurchaseInterval': np.nan
    })

# Get unique invoice dates per customer
invoice_dates = df_clean.groupby(['CustomerID', 'InvoiceNo'])['InvoiceDate'].first().reset_index()
intervals = invoice_dates.groupby('CustomerID')['InvoiceDate'].apply(calculate_purchase_intervals).unstack().reset_index()

rfm_advanced = rfm_advanced.merge(intervals, on='CustomerID', how='left')

# Fill NaN intervals for single-purchase customers
rfm_advanced['AvgPurchaseInterval'] = rfm_advanced['AvgPurchaseInterval'].fillna(rfm_advanced['Recency'])
rfm_advanced['StdPurchaseInterval'] = rfm_advanced['StdPurchaseInterval'].fillna(0)

print(f"\n✅ Advanced Features Created:")
print(f"   Total features: {len(rfm_advanced.columns) - 1}")
feature_list = [col for col in rfm_advanced.columns if col not in ['CustomerID', 'Country']]
for i, feat in enumerate(feature_list, 1):
    print(f"   {i:2d}. {feat}")

# =============================================================================
# SECTION 5: MULTI-TIME WINDOW RFM ANALYSIS
# =============================================================================
print("\n" + "="*80)
print("SECTION 5: MULTI-TIME WINDOW RFM ANALYSIS")
print("="*80)

time_windows = [30, 90, 180, 365]  # days

def calculate_rfm_for_window(df, reference_date, window_days):
    """Calculate RFM for a specific time window"""
    window_start = reference_date - timedelta(days=window_days)
    df_window = df[df['InvoiceDate'] >= window_start]
    
    if len(df_window) == 0:
        return None
    
    rfm_window = df_window.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalAmount': 'sum'
    }).reset_index()
    
    rfm_window.columns = ['CustomerID', f'Recency_{window_days}d', 
                          f'Frequency_{window_days}d', f'Monetary_{window_days}d']
    return rfm_window

print(f"\n📊 RFM Metrics by Time Window:")
multi_window_rfm = rfm_advanced[['CustomerID']].copy()

for window in time_windows:
    window_rfm = calculate_rfm_for_window(df_clean, reference_date, window)
    if window_rfm is not None:
        multi_window_rfm = multi_window_rfm.merge(window_rfm, on='CustomerID', how='left')
        active_customers = window_rfm['CustomerID'].nunique()
        print(f"   {window:3d}-day window: {active_customers:,} active customers")

# Merge multi-window RFM with advanced features
rfm_advanced = rfm_advanced.merge(multi_window_rfm.drop('CustomerID', axis=1), 
                                   left_index=True, right_index=True, how='left')

# =============================================================================
# SECTION 6: RFM SCORING METHODS
# =============================================================================
print("\n" + "="*80)
print("SECTION 6: RFM SCORING METHODS")
print("="*80)

# 6.1 QUINTILE SCORING (1-5)
print("\n📊 Method 1: Quintile Scoring (1-5)")
rfm_advanced['R_Score'] = pd.qcut(rfm_advanced['Recency'], q=5, labels=[5,4,3,2,1], duplicates='drop')
rfm_advanced['F_Score'] = pd.qcut(rfm_advanced['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5], duplicates='drop')
rfm_advanced['M_Score'] = pd.qcut(rfm_advanced['Monetary'].rank(method='first'), q=5, labels=[1,2,3,4,5], duplicates='drop')

rfm_advanced['R_Score'] = rfm_advanced['R_Score'].astype(int)
rfm_advanced['F_Score'] = rfm_advanced['F_Score'].astype(int)
rfm_advanced['M_Score'] = rfm_advanced['M_Score'].astype(int)

rfm_advanced['RFM_Score'] = rfm_advanced['R_Score'].astype(str) + rfm_advanced['F_Score'].astype(str) + rfm_advanced['M_Score'].astype(str)
rfm_advanced['RFM_Sum'] = rfm_advanced['R_Score'] + rfm_advanced['F_Score'] + rfm_advanced['M_Score']

# 6.2 DECILE SCORING (1-10)
print("📊 Method 2: Decile Scoring (1-10)")
rfm_advanced['R_Decile'] = pd.qcut(rfm_advanced['Recency'], q=10, labels=range(10,0,-1), duplicates='drop').astype(int)
rfm_advanced['F_Decile'] = pd.qcut(rfm_advanced['Frequency'].rank(method='first'), q=10, labels=range(1,11), duplicates='drop').astype(int)
rfm_advanced['M_Decile'] = pd.qcut(rfm_advanced['Monetary'].rank(method='first'), q=10, labels=range(1,11), duplicates='drop').astype(int)

# 6.3 WEIGHTED SCORING (custom weights)
print("📊 Method 3: Weighted Scoring (R:30%, F:30%, M:40%)")
weights = {'R': 0.30, 'F': 0.30, 'M': 0.40}
rfm_advanced['Weighted_Score'] = (
    rfm_advanced['R_Score'] * weights['R'] + 
    rfm_advanced['F_Score'] * weights['F'] + 
    rfm_advanced['M_Score'] * weights['M']
)

# 6.4 SEGMENT MAPPING TABLE
print("📊 Method 4: Rule-Based Segment Mapping")

def map_rfm_segment(row):
    r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
    
    # Champions: Recent, frequent, high spenders
    if r >= 4 and f >= 4 and m >= 4:
        return 'Champions'
    # Loyal Customers: Frequent buyers
    elif f >= 4 and m >= 3:
        return 'Loyal Customers'
    # Potential Loyalists: Recent customers with moderate frequency
    elif r >= 4 and f >= 2 and f <= 4:
        return 'Potential Loyalists'
    # New Customers: Very recent, low frequency
    elif r >= 4 and f <= 2:
        return 'New Customers'
    # Promising: Recent with some potential
    elif r >= 3 and f >= 2 and m >= 2:
        return 'Promising'
    # Need Attention: Above average but haven't purchased recently
    elif r >= 2 and r <= 3 and f >= 3 and m >= 3:
        return 'Need Attention'
    # About to Sleep: Below average, risk of churning
    elif r >= 2 and r <= 3 and f <= 2:
        return 'About to Sleep'
    # At Risk: Used to be good customers
    elif r <= 2 and f >= 3:
        return 'At Risk'
    # Cannot Lose Them: Big spenders who haven't returned
    elif r <= 2 and f >= 4 and m >= 4:
        return 'Cannot Lose Them'
    # Hibernating: Low activity
    elif r <= 2 and f <= 2 and m <= 2:
        return 'Hibernating'
    # Lost: Haven't purchased in a long time
    elif r == 1:
        return 'Lost'
    else:
        return 'Others'

rfm_advanced['Segment'] = rfm_advanced.apply(map_rfm_segment, axis=1)

segment_dist = rfm_advanced['Segment'].value_counts()
print(f"\n📊 Segment Distribution:")
for seg, count in segment_dist.items():
    pct = count / len(rfm_advanced) * 100
    print(f"   {seg:20s}: {count:5d} ({pct:5.1f}%)")

# =============================================================================
# SECTION 7: FEATURE SCALING & PREPARATION FOR CLUSTERING
# =============================================================================
print("\n" + "="*80)
print("SECTION 7: FEATURE SCALING & PREPARATION FOR CLUSTERING")
print("="*80)

# Select features for clustering
clustering_features = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 
                       'Tenure', 'UniqueProducts', 'AvgItemsPerOrder']

# Prepare data
X = rfm_advanced[clustering_features].copy()

# Handle any remaining NaN values
X = X.fillna(X.median())

# Log transform skewed features
for col in ['Monetary', 'Frequency', 'AvgOrderValue', 'UniqueProducts']:
    X[f'{col}_log'] = np.log1p(X[col])
    
# Create feature set for clustering (log-transformed where appropriate)
X_cluster = X[['Recency', 'Frequency_log', 'Monetary_log', 'AvgOrderValue_log', 
               'Tenure', 'UniqueProducts_log', 'AvgItemsPerOrder']].copy()

# Scaling comparison
print("\n📊 Scaling Methods Comparison:")

# Standard Scaler
scaler_standard = StandardScaler()
X_standard = scaler_standard.fit_transform(X_cluster)

# Robust Scaler (better for outliers)
scaler_robust = RobustScaler()
X_robust = scaler_robust.fit_transform(X_cluster)

print("   StandardScaler: Mean=0, Std=1 (sensitive to outliers)")
print("   RobustScaler: Median-centered (robust to outliers)")

# Use robust scaler for main analysis
X_scaled = X_robust
feature_names = X_cluster.columns.tolist()

print(f"\n✅ Final clustering dataset: {X_scaled.shape[0]} customers × {X_scaled.shape[1]} features")

# =============================================================================
# SECTION 8: OPTIMAL CLUSTER NUMBER DETERMINATION
# =============================================================================
print("\n" + "="*80)
print("SECTION 8: OPTIMAL CLUSTER NUMBER DETERMINATION")
print("="*80)

# 8.1 Elbow Method
print("\n📊 Running Elbow Method...")
k_range = range(2, 12)
inertias = []
silhouettes = []
calinskis = []
davies_bouldins = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))
    calinskis.append(calinski_harabasz_score(X_scaled, labels))
    davies_bouldins.append(davies_bouldin_score(X_scaled, labels))

# Find optimal K using multiple methods
optimal_k_silhouette = k_range[np.argmax(silhouettes)]
optimal_k_calinski = k_range[np.argmax(calinskis)]
optimal_k_davies = k_range[np.argmin(davies_bouldins)]

print(f"\n📊 Cluster Validation Metrics:")
print(f"   Best K by Silhouette Score: {optimal_k_silhouette} (score: {max(silhouettes):.3f})")
print(f"   Best K by Calinski-Harabasz: {optimal_k_calinski} (score: {max(calinskis):.0f})")
print(f"   Best K by Davies-Bouldin: {optimal_k_davies} (score: {min(davies_bouldins):.3f})")

# Consensus optimal K
optimal_k = int(np.median([optimal_k_silhouette, optimal_k_calinski, optimal_k_davies]))
print(f"\n✅ Selected Optimal K (consensus): {optimal_k}")

# =============================================================================
# SECTION 9: MULTIPLE CLUSTERING ALGORITHMS
# =============================================================================
print("\n" + "="*80)
print("SECTION 9: MULTIPLE CLUSTERING ALGORITHMS")
print("="*80)

clustering_results = {}

# 9.1 K-Means
print("\n📊 Algorithm 1: K-Means Clustering")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
rfm_advanced['Cluster_KMeans'] = kmeans.fit_predict(X_scaled)
clustering_results['KMeans'] = {
    'labels': rfm_advanced['Cluster_KMeans'].values,
    'silhouette': silhouette_score(X_scaled, rfm_advanced['Cluster_KMeans'])
}
print(f"   Silhouette Score: {clustering_results['KMeans']['silhouette']:.3f}")

# 9.2 Agglomerative Clustering
print("\n📊 Algorithm 2: Agglomerative (Hierarchical) Clustering")
agg = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
rfm_advanced['Cluster_Agglom'] = agg.fit_predict(X_scaled)
clustering_results['Agglomerative'] = {
    'labels': rfm_advanced['Cluster_Agglom'].values,
    'silhouette': silhouette_score(X_scaled, rfm_advanced['Cluster_Agglom'])
}
print(f"   Silhouette Score: {clustering_results['Agglomerative']['silhouette']:.3f}")

# 9.3 Gaussian Mixture Model
print("\n📊 Algorithm 3: Gaussian Mixture Model (GMM)")
gmm = GaussianMixture(n_components=optimal_k, random_state=42, covariance_type='full')
rfm_advanced['Cluster_GMM'] = gmm.fit_predict(X_scaled)
rfm_advanced['GMM_Proba_Max'] = gmm.predict_proba(X_scaled).max(axis=1)
clustering_results['GMM'] = {
    'labels': rfm_advanced['Cluster_GMM'].values,
    'silhouette': silhouette_score(X_scaled, rfm_advanced['Cluster_GMM'])
}
print(f"   Silhouette Score: {clustering_results['GMM']['silhouette']:.3f}")
print(f"   BIC Score: {gmm.bic(X_scaled):.0f}")

# 9.4 DBSCAN
print("\n📊 Algorithm 4: DBSCAN (Density-Based)")
from sklearn.neighbors import NearestNeighbors
# Find optimal eps using k-distance graph
nn = NearestNeighbors(n_neighbors=5)
nn.fit(X_scaled)
distances, _ = nn.kneighbors(X_scaled)
eps_optimal = np.percentile(distances[:, -1], 90)

dbscan = DBSCAN(eps=eps_optimal, min_samples=5)
rfm_advanced['Cluster_DBSCAN'] = dbscan.fit_predict(X_scaled)
n_clusters_dbscan = len(set(rfm_advanced['Cluster_DBSCAN'])) - (1 if -1 in rfm_advanced['Cluster_DBSCAN'].values else 0)
noise_pct = (rfm_advanced['Cluster_DBSCAN'] == -1).sum() / len(rfm_advanced) * 100
print(f"   Clusters found: {n_clusters_dbscan}")
print(f"   Noise points: {noise_pct:.1f}%")
if n_clusters_dbscan >= 2:
    mask = rfm_advanced['Cluster_DBSCAN'] != -1
    if mask.sum() > n_clusters_dbscan:
        clustering_results['DBSCAN'] = {
            'labels': rfm_advanced.loc[mask, 'Cluster_DBSCAN'].values,
            'silhouette': silhouette_score(X_scaled[mask], rfm_advanced.loc[mask, 'Cluster_DBSCAN'])
        }
        print(f"   Silhouette Score (excl. noise): {clustering_results['DBSCAN']['silhouette']:.3f}")

# 9.5 HDBSCAN
if HDBSCAN_AVAILABLE:
    print("\n📊 Algorithm 5: HDBSCAN (Hierarchical Density-Based)")
    hdb = hdbscan.HDBSCAN(min_cluster_size=50, min_samples=5)
    rfm_advanced['Cluster_HDBSCAN'] = hdb.fit_predict(X_scaled)
    n_clusters_hdbscan = len(set(rfm_advanced['Cluster_HDBSCAN'])) - (1 if -1 in rfm_advanced['Cluster_HDBSCAN'].values else 0)
    noise_pct_hdbscan = (rfm_advanced['Cluster_HDBSCAN'] == -1).sum() / len(rfm_advanced) * 100
    print(f"   Clusters found: {n_clusters_hdbscan}")
    print(f"   Noise points: {noise_pct_hdbscan:.1f}%")
    
    if n_clusters_hdbscan >= 2:
        mask = rfm_advanced['Cluster_HDBSCAN'] != -1
        if mask.sum() > n_clusters_hdbscan:
            clustering_results['HDBSCAN'] = {
                'labels': rfm_advanced.loc[mask, 'Cluster_HDBSCAN'].values,
                'silhouette': silhouette_score(X_scaled[mask], rfm_advanced.loc[mask, 'Cluster_HDBSCAN'])
            }
            print(f"   Silhouette Score (excl. noise): {clustering_results['HDBSCAN']['silhouette']:.3f}")

# Algorithm Comparison Summary
print("\n" + "="*60)
print("📊 CLUSTERING ALGORITHM COMPARISON")
print("="*60)
for algo, results in clustering_results.items():
    print(f"   {algo:15s}: Silhouette = {results['silhouette']:.3f}")

best_algo = max(clustering_results.keys(), key=lambda x: clustering_results[x]['silhouette'])
print(f"\n✅ Best Performing Algorithm: {best_algo}")

# Use K-Means as primary clustering (most interpretable)
rfm_advanced['Primary_Cluster'] = rfm_advanced['Cluster_KMeans']

# =============================================================================
# SECTION 10: CLUSTER PROFILING & INTERPRETATION
# =============================================================================
print("\n" + "="*80)
print("SECTION 10: CLUSTER PROFILING & INTERPRETATION")
print("="*80)

# Profile each cluster
cluster_profile = rfm_advanced.groupby('Primary_Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': ['mean', 'sum'],
    'AvgOrderValue': 'mean',
    'Tenure': 'mean',
    'UniqueProducts': 'mean',
    'CustomerID': 'count'
}).round(2)

cluster_profile.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Total_Revenue',
                           'Avg_OrderValue', 'Avg_Tenure', 'Avg_Products', 'Customer_Count']

# Calculate percentage of total revenue
total_revenue = cluster_profile['Total_Revenue'].sum()
cluster_profile['Revenue_Pct'] = (cluster_profile['Total_Revenue'] / total_revenue * 100).round(1)
cluster_profile['Customer_Pct'] = (cluster_profile['Customer_Count'] / cluster_profile['Customer_Count'].sum() * 100).round(1)

# Assign descriptive labels based on cluster characteristics
def assign_cluster_label(row):
    if row['Avg_Recency'] < 50 and row['Avg_Frequency'] > 5 and row['Avg_Monetary'] > 1500:
        return 'VIP Champions'
    elif row['Avg_Recency'] < 50 and row['Avg_Frequency'] > 3:
        return 'Loyal Active'
    elif row['Avg_Recency'] < 100 and row['Avg_Monetary'] > 500:
        return 'High Value'
    elif row['Avg_Recency'] > 200 and row['Avg_Frequency'] > 3:
        return 'At Risk High Value'
    elif row['Avg_Recency'] > 200:
        return 'Churned/Lost'
    elif row['Avg_Frequency'] <= 2:
        return 'New/Casual'
    else:
        return 'Developing'

cluster_profile['Cluster_Label'] = cluster_profile.apply(assign_cluster_label, axis=1)

print("\n📊 Cluster Profiles:")
print(cluster_profile.to_string())

# Map labels back to main dataframe
label_map = cluster_profile['Cluster_Label'].to_dict()
rfm_advanced['Cluster_Label'] = rfm_advanced['Primary_Cluster'].map(label_map)

# =============================================================================
# SECTION 11: CHURN RISK SCORING & PREDICTIVE MODEL
# =============================================================================
print("\n" + "="*80)
print("SECTION 11: CHURN RISK SCORING & PREDICTIVE MODEL")
print("="*80)

# 11.1 Rule-Based Churn Score
def calculate_churn_risk(row):
    risk_score = 0
    
    # Recency component (higher recency = higher risk)
    if row['Recency'] > 180:
        risk_score += 40
    elif row['Recency'] > 90:
        risk_score += 25
    elif row['Recency'] > 60:
        risk_score += 15
    elif row['Recency'] > 30:
        risk_score += 5
    
    # Frequency trend (low frequency = higher risk)
    if row['Frequency'] == 1:
        risk_score += 30
    elif row['Frequency'] <= 2:
        risk_score += 15
    elif row['Frequency'] <= 4:
        risk_score += 5
    
    # Monetary trend (low value = easier to churn)
    monetary_percentile = row['Monetary'] / rfm_advanced['Monetary'].max()
    if monetary_percentile < 0.1:
        risk_score += 15
    elif monetary_percentile < 0.25:
        risk_score += 10
    
    # Purchase interval irregularity
    if pd.notna(row['StdPurchaseInterval']) and row['StdPurchaseInterval'] > 30:
        risk_score += 10
    
    return min(risk_score, 100)

rfm_advanced['Churn_Risk_Score'] = rfm_advanced.apply(calculate_churn_risk, axis=1)

# Categorize churn risk
rfm_advanced['Churn_Risk_Category'] = pd.cut(rfm_advanced['Churn_Risk_Score'], 
                                              bins=[0, 25, 50, 75, 100],
                                              labels=['Low', 'Medium', 'High', 'Critical'])

print("\n📊 Churn Risk Distribution:")
print(rfm_advanced['Churn_Risk_Category'].value_counts().to_string())

# 11.2 Predictive Churn Model (using cluster transitions as proxy)
# Create a binary churn indicator based on recency
rfm_advanced['Is_Churned'] = (rfm_advanced['Recency'] > 90).astype(int)

# Features for prediction
pred_features = ['Frequency', 'Monetary', 'AvgOrderValue', 'Tenure', 
                 'UniqueProducts', 'AvgItemsPerOrder', 'SpendingConsistency']

X_pred = rfm_advanced[pred_features].fillna(0)
y_pred = rfm_advanced['Is_Churned']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_pred, y_pred, test_size=0.3, random_state=42)

# Gradient Boosting Classifier
print("\n📊 Training Churn Prediction Model...")
gb_model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
gb_model.fit(X_train, y_train)

train_score = gb_model.score(X_train, y_train)
test_score = gb_model.score(X_test, y_test)
print(f"   Training Accuracy: {train_score:.3f}")
print(f"   Test Accuracy: {test_score:.3f}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': pred_features,
    'Importance': gb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n📊 Churn Prediction Feature Importance:")
for _, row in feature_importance.iterrows():
    print(f"   {row['Feature']:25s}: {row['Importance']:.3f}")

# Get predicted churn probabilities
rfm_advanced['Churn_Probability'] = gb_model.predict_proba(X_pred)[:, 1]

# =============================================================================
# SECTION 12: CUSTOMER LIFETIME VALUE (CLV) ESTIMATION
# =============================================================================
print("\n" + "="*80)
print("SECTION 12: CUSTOMER LIFETIME VALUE (CLV) ESTIMATION")
print("="*80)

# Simple CLV Model: Historical CLV + Predicted Future Value
# Historical CLV = Total Monetary Value
rfm_advanced['Historical_CLV'] = rfm_advanced['Monetary']

# Predicted CLV using purchase patterns
# CLV = (Avg Order Value × Purchase Frequency × Predicted Active Months) × (1 - Churn Probability)
avg_customer_lifespan_months = 12  # Assumption: 1 year customer lifespan

rfm_advanced['Predicted_Monthly_Value'] = (rfm_advanced['AvgOrderValue'] * 
                                            rfm_advanced['PurchaseFrequencyRate'])
rfm_advanced['Predicted_CLV'] = (rfm_advanced['Predicted_Monthly_Value'] * 
                                  avg_customer_lifespan_months * 
                                  (1 - rfm_advanced['Churn_Probability']))

# Total CLV
rfm_advanced['Total_CLV'] = rfm_advanced['Historical_CLV'] + rfm_advanced['Predicted_CLV']

# CLV Segments
rfm_advanced['CLV_Segment'] = pd.qcut(rfm_advanced['Total_CLV'], q=5, 
                                       labels=['Bronze', 'Silver', 'Gold', 'Platinum', 'Diamond'])

print("\n📊 CLV Segment Summary:")
clv_summary = rfm_advanced.groupby('CLV_Segment').agg({
    'Total_CLV': ['mean', 'sum'],
    'CustomerID': 'count',
    'Churn_Probability': 'mean'
}).round(2)
clv_summary.columns = ['Avg_CLV', 'Total_CLV', 'Customer_Count', 'Avg_Churn_Prob']
print(clv_summary.to_string())

# =============================================================================
# SECTION 13: MARKETING STRATEGY RECOMMENDATIONS
# =============================================================================
print("\n" + "="*80)
print("SECTION 13: MARKETING STRATEGY RECOMMENDATIONS")
print("="*80)

marketing_strategies = {
    'Champions': {
        'Strategy': 'Reward & Retain',
        'Actions': ['VIP loyalty program', 'Early access to new products', 'Exclusive discounts', 'Referral program'],
        'Channel': 'Email, SMS, Direct Mail',
        'Budget_Priority': 'Medium (retain value)'
    },
    'Loyal Customers': {
        'Strategy': 'Upsell & Cross-sell',
        'Actions': ['Product recommendations', 'Bundle offers', 'Loyalty points', 'Birthday rewards'],
        'Channel': 'Email, App notifications',
        'Budget_Priority': 'Medium'
    },
    'Potential Loyalists': {
        'Strategy': 'Convert to Loyal',
        'Actions': ['Membership offers', 'First purchase anniversary', 'Category expansion', 'Feedback surveys'],
        'Channel': 'Email, Retargeting ads',
        'Budget_Priority': 'High (high ROI potential)'
    },
    'New Customers': {
        'Strategy': 'Onboarding & Engagement',
        'Actions': ['Welcome series', 'Second purchase discount', 'Product education', 'How-to guides'],
        'Channel': 'Email, SMS',
        'Budget_Priority': 'High'
    },
    'Promising': {
        'Strategy': 'Nurture & Develop',
        'Actions': ['Limited-time offers', 'Free shipping threshold', 'Product reviews request', 'Social engagement'],
        'Channel': 'Email, Social Media',
        'Budget_Priority': 'Medium'
    },
    'Need Attention': {
        'Strategy': 'Re-engage',
        'Actions': ['Win-back campaign', 'Personalized recommendations', 'Feedback request', 'Special offer'],
        'Channel': 'Email, Retargeting',
        'Budget_Priority': 'Medium-High'
    },
    'About to Sleep': {
        'Strategy': 'Wake Up Campaign',
        'Actions': ['Time-limited discount', 'Miss you message', 'New arrivals showcase', 'Survey for preferences'],
        'Channel': 'Email, SMS',
        'Budget_Priority': 'Medium'
    },
    'At Risk': {
        'Strategy': 'Urgent Win-Back',
        'Actions': ['Aggressive discount', 'Personal outreach', 'Satisfaction survey', 'Problem resolution'],
        'Channel': 'Email, Phone, Direct Mail',
        'Budget_Priority': 'High (save revenue)'
    },
    'Cannot Lose Them': {
        'Strategy': 'Immediate Recovery',
        'Actions': ['Personal call/email', 'Exclusive comeback offer', 'VIP reinstatement', 'Issue resolution'],
        'Channel': 'Phone, Email, Direct Mail',
        'Budget_Priority': 'Very High'
    },
    'Hibernating': {
        'Strategy': 'Reactivation',
        'Actions': ['Re-introduction campaign', 'Major discount', 'New product launch', 'Brand refresh'],
        'Channel': 'Email, Retargeting',
        'Budget_Priority': 'Low-Medium'
    },
    'Lost': {
        'Strategy': 'Last Attempt',
        'Actions': ['Final win-back offer', 'Unsubscribe survey', 'Brand awareness', 'Archive after attempt'],
        'Channel': 'Email',
        'Budget_Priority': 'Low'
    }
}

# Add marketing strategy to dataframe
rfm_advanced['Marketing_Strategy'] = rfm_advanced['Segment'].map(
    lambda x: marketing_strategies.get(x, {}).get('Strategy', 'General'))

print("\n📊 Segment-Based Marketing Strategies:")
for segment in rfm_advanced['Segment'].unique():
    if segment in marketing_strategies:
        strat = marketing_strategies[segment]
        count = (rfm_advanced['Segment'] == segment).sum()
        print(f"\n🎯 {segment} ({count:,} customers)")
        print(f"   Strategy: {strat['Strategy']}")
        print(f"   Actions: {', '.join(strat['Actions'][:2])}...")
        print(f"   Channel: {strat['Channel']}")
        print(f"   Budget: {strat['Budget_Priority']}")

# =============================================================================
# SECTION 14: VISUALIZATIONS
# =============================================================================
print("\n" + "="*80)
print("SECTION 14: GENERATING VISUALIZATIONS")
print("="*80)

# Create figure with multiple subplots
fig = plt.figure(figsize=(24, 32))

# 14.1 RFM Distribution
ax1 = fig.add_subplot(5, 3, 1)
rfm_advanced['Recency'].hist(bins=50, ax=ax1, color='steelblue', edgecolor='white')
ax1.set_title('Recency Distribution', fontsize=12, fontweight='bold')
ax1.set_xlabel('Days Since Last Purchase')
ax1.axvline(rfm_advanced['Recency'].median(), color='red', linestyle='--', label=f'Median: {rfm_advanced["Recency"].median():.0f}')
ax1.legend()

ax2 = fig.add_subplot(5, 3, 2)
rfm_advanced['Frequency'].hist(bins=50, ax=ax2, color='forestgreen', edgecolor='white')
ax2.set_title('Frequency Distribution', fontsize=12, fontweight='bold')
ax2.set_xlabel('Number of Orders')
ax2.axvline(rfm_advanced['Frequency'].median(), color='red', linestyle='--', label=f'Median: {rfm_advanced["Frequency"].median():.0f}')
ax2.legend()

ax3 = fig.add_subplot(5, 3, 3)
rfm_advanced['Monetary'].apply(lambda x: min(x, rfm_advanced['Monetary'].quantile(0.95))).hist(bins=50, ax=ax3, color='darkorange', edgecolor='white')
ax3.set_title('Monetary Distribution (capped at 95th pctl)', fontsize=12, fontweight='bold')
ax3.set_xlabel('Total Spend ($)')
ax3.axvline(rfm_advanced['Monetary'].median(), color='red', linestyle='--', label=f'Median: ${rfm_advanced["Monetary"].median():.0f}')
ax3.legend()

# 14.2 Elbow Method & Silhouette Scores
ax4 = fig.add_subplot(5, 3, 4)
ax4.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
ax4.set_title('Elbow Method for Optimal K', fontsize=12, fontweight='bold')
ax4.set_xlabel('Number of Clusters (K)')
ax4.set_ylabel('Inertia')
ax4.axvline(optimal_k, color='red', linestyle='--', label=f'Selected K={optimal_k}')
ax4.legend()

ax5 = fig.add_subplot(5, 3, 5)
ax5.plot(k_range, silhouettes, 'go-', linewidth=2, markersize=8)
ax5.set_title('Silhouette Score by K', fontsize=12, fontweight='bold')
ax5.set_xlabel('Number of Clusters (K)')
ax5.set_ylabel('Silhouette Score')
ax5.axvline(optimal_k_silhouette, color='red', linestyle='--', label=f'Best K={optimal_k_silhouette}')
ax5.legend()

# 14.3 Segment Distribution
ax6 = fig.add_subplot(5, 3, 6)
segment_counts = rfm_advanced['Segment'].value_counts()
colors = plt.cm.Set3(np.linspace(0, 1, len(segment_counts)))
bars = ax6.barh(segment_counts.index, segment_counts.values, color=colors)
ax6.set_title('Customer Segments Distribution', fontsize=12, fontweight='bold')
ax6.set_xlabel('Number of Customers')
for bar, val in zip(bars, segment_counts.values):
    ax6.text(val + 20, bar.get_y() + bar.get_height()/2, f'{val:,}', va='center', fontsize=9)

# 14.4 RFM Score Heatmap
ax7 = fig.add_subplot(5, 3, 7)
rfm_heatmap = rfm_advanced.groupby(['R_Score', 'F_Score']).size().unstack(fill_value=0)
sns.heatmap(rfm_heatmap, annot=True, fmt='d', cmap='YlOrRd', ax=ax7)
ax7.set_title('RFM Score Heatmap (R vs F)', fontsize=12, fontweight='bold')
ax7.set_xlabel('Frequency Score')
ax7.set_ylabel('Recency Score')

# 14.5 Cluster Scatter (R vs M)
ax8 = fig.add_subplot(5, 3, 8)
scatter = ax8.scatter(rfm_advanced['Recency'], 
                      np.log1p(rfm_advanced['Monetary']),
                      c=rfm_advanced['Primary_Cluster'], 
                      cmap='viridis', alpha=0.6, s=20)
ax8.set_title('Clusters: Recency vs Monetary (log)', fontsize=12, fontweight='bold')
ax8.set_xlabel('Recency (days)')
ax8.set_ylabel('Log(Monetary)')
plt.colorbar(scatter, ax=ax8, label='Cluster')

# 14.6 Cluster Scatter (F vs M)
ax9 = fig.add_subplot(5, 3, 9)
scatter2 = ax9.scatter(np.log1p(rfm_advanced['Frequency']), 
                       np.log1p(rfm_advanced['Monetary']),
                       c=rfm_advanced['Primary_Cluster'], 
                       cmap='viridis', alpha=0.6, s=20)
ax9.set_title('Clusters: Frequency vs Monetary (log)', fontsize=12, fontweight='bold')
ax9.set_xlabel('Log(Frequency)')
ax9.set_ylabel('Log(Monetary)')
plt.colorbar(scatter2, ax=ax9, label='Cluster')

# 14.7 Churn Risk Distribution
ax10 = fig.add_subplot(5, 3, 10)
churn_counts = rfm_advanced['Churn_Risk_Category'].value_counts()
colors_churn = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
ax10.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', 
         colors=colors_churn, explode=[0.02]*len(churn_counts))
ax10.set_title('Churn Risk Distribution', fontsize=12, fontweight='bold')

# 14.8 CLV by Segment
ax11 = fig.add_subplot(5, 3, 11)
clv_by_segment = rfm_advanced.groupby('Segment')['Total_CLV'].mean().sort_values(ascending=True)
bars = ax11.barh(clv_by_segment.index, clv_by_segment.values, color='teal')
ax11.set_title('Average CLV by Segment', fontsize=12, fontweight='bold')
ax11.set_xlabel('Average CLV ($)')
for bar, val in zip(bars, clv_by_segment.values):
    ax11.text(val + 50, bar.get_y() + bar.get_height()/2, f'${val:,.0f}', va='center', fontsize=9)

# 14.9 Feature Importance for Churn
ax12 = fig.add_subplot(5, 3, 12)
colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feature_importance)))
bars = ax12.barh(feature_importance['Feature'], feature_importance['Importance'], color=colors_fi)
ax12.set_title('Churn Prediction Feature Importance', fontsize=12, fontweight='bold')
ax12.set_xlabel('Importance')

# 14.10 PCA Visualization
ax13 = fig.add_subplot(5, 3, 13)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
scatter_pca = ax13.scatter(X_pca[:, 0], X_pca[:, 1], 
                           c=rfm_advanced['Primary_Cluster'], 
                           cmap='viridis', alpha=0.6, s=20)
ax13.set_title(f'PCA Visualization (Var: {pca.explained_variance_ratio_.sum()*100:.1f}%)', fontsize=12, fontweight='bold')
ax13.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax13.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.colorbar(scatter_pca, ax=ax13, label='Cluster')

# 14.11 Cluster Profile Radar Chart
ax14 = fig.add_subplot(5, 3, 14, projection='polar')
# Normalize cluster profiles for radar chart
profile_cols = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Avg_OrderValue', 'Avg_Tenure']
radar_data = cluster_profile[profile_cols].copy()
radar_data = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())

angles = np.linspace(0, 2 * np.pi, len(profile_cols), endpoint=False).tolist()
angles += angles[:1]

for idx in radar_data.index[:4]:  # Top 4 clusters
    values = radar_data.loc[idx].tolist()
    values += values[:1]
    ax14.plot(angles, values, linewidth=2, label=f'Cluster {idx}')
    ax14.fill(angles, values, alpha=0.1)

ax14.set_xticks(angles[:-1])
ax14.set_xticklabels(profile_cols, size=8)
ax14.set_title('Cluster Profiles (Normalized)', fontsize=12, fontweight='bold')
ax14.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)

# 14.12 Revenue Concentration (Pareto)
ax15 = fig.add_subplot(5, 3, 15)
sorted_monetary = rfm_advanced['Monetary'].sort_values(ascending=False).reset_index(drop=True)
cumulative_revenue = sorted_monetary.cumsum() / sorted_monetary.sum() * 100
customer_pct = np.arange(1, len(cumulative_revenue) + 1) / len(cumulative_revenue) * 100

ax15.plot(customer_pct, cumulative_revenue, 'b-', linewidth=2)
ax15.fill_between(customer_pct, cumulative_revenue, alpha=0.3)
ax15.axhline(80, color='red', linestyle='--', label='80% Revenue')
ax15.axvline(20, color='green', linestyle='--', label='20% Customers')

# Find what % of customers generate 80% revenue
idx_80 = np.argmax(cumulative_revenue >= 80)
pct_customers_80 = customer_pct[idx_80]
ax15.scatter([pct_customers_80], [80], color='red', s=100, zorder=5)
ax15.annotate(f'{pct_customers_80:.1f}% customers\ngenerate 80% revenue', 
              xy=(pct_customers_80, 80), xytext=(pct_customers_80+20, 70),
              fontsize=9, arrowprops=dict(arrowstyle='->', color='red'))

ax15.set_title('Revenue Concentration (Pareto Analysis)', fontsize=12, fontweight='bold')
ax15.set_xlabel('% of Customers')
ax15.set_ylabel('% of Cumulative Revenue')
ax15.legend(loc='lower right')
ax15.set_xlim(0, 100)
ax15.set_ylim(0, 100)

plt.tight_layout()
plt.savefig('/home/claude/rfm_analysis_visualizations.png', dpi=150, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✅ Saved: rfm_analysis_visualizations.png")

# =============================================================================
# SECTION 15: UMAP VISUALIZATION (if available)
# =============================================================================
if UMAP_AVAILABLE:
    print("\n📊 Generating UMAP Visualization...")
    fig_umap, ax_umap = plt.subplots(figsize=(12, 10))
    
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_scaled)
    
    scatter = ax_umap.scatter(X_umap[:, 0], X_umap[:, 1], 
                              c=rfm_advanced['Primary_Cluster'], 
                              cmap='viridis', alpha=0.6, s=15)
    ax_umap.set_title('UMAP Visualization of Customer Clusters', fontsize=14, fontweight='bold')
    ax_umap.set_xlabel('UMAP 1')
    ax_umap.set_ylabel('UMAP 2')
    plt.colorbar(scatter, ax=ax_umap, label='Cluster')
    
    plt.tight_layout()
    plt.savefig('/home/claude/rfm_umap_visualization.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("✅ Saved: rfm_umap_visualization.png")

# =============================================================================
# SECTION 16: EXPORT RESULTS
# =============================================================================
print("\n" + "="*80)
print("SECTION 16: EXPORTING RESULTS")
print("="*80)

# Prepare final export dataframe
export_columns = [
    'CustomerID', 'Country',
    # Basic RFM
    'Recency', 'Frequency', 'Monetary',
    # RFM Scores
    'R_Score', 'F_Score', 'M_Score', 'RFM_Score', 'RFM_Sum', 'Weighted_Score',
    # Advanced Features
    'AvgOrderValue', 'Tenure', 'ActivePeriod', 'UniqueProducts', 
    'AvgItemsPerOrder', 'PurchaseFrequencyRate', 'ProductDiversity',
    'AvgPurchaseInterval', 'SpendingConsistency',
    # Segmentation
    'Segment', 'Primary_Cluster', 'Cluster_Label',
    # Risk & Value
    'Churn_Risk_Score', 'Churn_Risk_Category', 'Churn_Probability',
    'Historical_CLV', 'Predicted_CLV', 'Total_CLV', 'CLV_Segment',
    # Marketing
    'Marketing_Strategy'
]

export_df = rfm_advanced[export_columns].copy()
export_df.to_csv('customer_segmentation_results.csv', index=False)
print(f"✅ Saved: customer_segmentation_results.csv ({len(export_df):,} customers)")

# Export cluster profiles
cluster_profile.to_csv('/home/claude/cluster_profiles.csv')
print("✅ Saved: cluster_profiles.csv")

# =============================================================================
# SECTION 17: EXECUTIVE SUMMARY
# =============================================================================
print("\n" + "="*80)
print("EXECUTIVE SUMMARY")
print("="*80)

total_customers = len(rfm_advanced)
total_revenue = rfm_advanced['Monetary'].sum()
avg_clv = rfm_advanced['Total_CLV'].mean()

print(f"""
📊 CUSTOMER SEGMENTATION ANALYSIS - KEY FINDINGS
{'='*60}

1. CUSTOMER BASE OVERVIEW
   • Total Customers Analyzed: {total_customers:,}
   • Total Revenue: ${total_revenue:,.0f}
   • Average Customer Lifetime Value: ${avg_clv:,.0f}
   • Revenue Concentration: {pct_customers_80:.1f}% of customers generate 80% of revenue

2. SEGMENTATION INSIGHTS
   • Optimal number of clusters: {optimal_k}
   • Best clustering algorithm: {best_algo} (Silhouette: {clustering_results[best_algo]['silhouette']:.3f})
   
3. TOP SEGMENTS BY VALUE
""")

# Top segments by revenue
top_segments = rfm_advanced.groupby('Segment').agg({
    'Monetary': 'sum',
    'CustomerID': 'count',
    'Churn_Risk_Score': 'mean'
}).sort_values('Monetary', ascending=False).head(5)

for seg, row in top_segments.iterrows():
    rev_pct = row['Monetary'] / total_revenue * 100
    print(f"   • {seg}: ${row['Monetary']:,.0f} ({rev_pct:.1f}% of revenue), {int(row['CustomerID']):,} customers")

print(f"""
4. CHURN RISK ANALYSIS
   • High/Critical Risk Customers: {((rfm_advanced['Churn_Risk_Category'] == 'High') | (rfm_advanced['Churn_Risk_Category'] == 'Critical')).sum():,}
   • At-Risk Revenue: ${rfm_advanced[rfm_advanced['Churn_Risk_Category'].isin(['High', 'Critical'])]['Monetary'].sum():,.0f}

5. ACTIONABLE RECOMMENDATIONS
   ✓ Focus retention efforts on 'At Risk' and 'Cannot Lose Them' segments
   ✓ Implement loyalty programs for 'Champions' and 'Loyal Customers'
   ✓ Create onboarding campaigns for 'New Customers' to drive repeat purchases
   ✓ Use predicted CLV to prioritize marketing budget allocation
   ✓ Monitor churn probability scores for early intervention

📁 FILES GENERATED:
   • customer_segmentation_results.csv - Full customer data with segments
   • cluster_profiles.csv - Cluster summary statistics
   • rfm_analysis_visualizations.png - Comprehensive visualization dashboard
""")

if UMAP_AVAILABLE:
    print("   • rfm_umap_visualization.png - UMAP cluster visualization")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
