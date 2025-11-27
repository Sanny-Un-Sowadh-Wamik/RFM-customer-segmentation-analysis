# Advanced RFM Customer Segmentation Dashboard

## 📊 Project Overview
A comprehensive customer segmentation analysis using RFM (Recency, Frequency, Monetary) methodology enhanced with machine learning clustering, churn prediction, and CLV modeling.

## 🚀 Quick Start

#Website: https://rfm-customer-segmentation-analysis-420.streamlit.app/
### Running the Streamlit Dashboard

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the dashboard:**
```bash
streamlit run streamlit_dashboard.py
```

3. **Open in browser:** Navigate to `http://localhost:8501`

### Running the Analysis Script
```bash
python advanced_rfm_segmentation.py
```

## 📁 Files Included

| File | Description |
|------|-------------|
| `streamlit_dashboard.py` | Interactive Streamlit dashboard |
| `advanced_rfm_segmentation.py` | Complete analysis Python script |
| `customer_segmentation_results.csv` | Full customer data with segments |
| `cluster_profiles.csv` | Cluster summary statistics |
| `rfm_analysis_visualizations.png` | Static visualization dashboard |
| `rfm_umap_visualization.png` | UMAP cluster visualization |
| `requirements.txt` | Python dependencies |

## 📈 Dashboard Features

### 🏠 Executive Summary
- KPI metrics (customers, revenue, CLV, churn risk)
- Segment distribution pie chart
- Revenue by segment bar chart
- Pareto analysis (revenue concentration)

### 📊 Segment Analysis
- Performance matrix table
- RFM score heatmaps
- Segment deep-dive with statistics

### ⚠️ Churn Risk
- Risk distribution by category
- Churn probability histogram
- High-priority customer list
- Churn prediction drivers

### 💎 CLV Analysis
- CLV tier distribution
- CLV vs Churn probability scatter
- Historical vs Predicted CLV comparison

### 🎯 Marketing Strategies
- Segment-specific strategies
- Recommended actions per segment
- Budget allocation recommendations
- Channel recommendations

### 🔍 Customer Lookup
- Search by Customer ID
- Filter by Segment, CLV Tier, or Risk Level
- Individual customer profiles

### 📈 Advanced Analytics
- Cohort analysis by tenure
- 3D RFM scatter plot
- Feature correlation matrix

## 🔬 Analysis Methodology

### Data Cleaning
- Removed null CustomerIDs
- Separated return transactions
- Removed invalid quantities/prices
- Detected outliers using IQR method

### RFM Scoring
- **Quintile Scoring (1-5):** Standard approach
- **Decile Scoring (1-10):** More granular
- **Weighted Scoring:** R:30%, F:30%, M:40%

### Customer Segments
| Segment | Description |
|---------|-------------|
| Champions | Best customers - recent, frequent, high spenders |
| Loyal Customers | Consistent buyers with strong engagement |
| Potential Loyalists | Recent customers with growth potential |
| New Customers | Recently acquired, need nurturing |
| Promising | Engaged and ready to grow |
| Need Attention | Above average but declining |
| About to Sleep | Risk of becoming inactive |
| At Risk | Previously valuable, slipping away |
| Hibernating | Long-inactive customers |
| Lost | Haven't engaged in a long time |

### Machine Learning Models
- **Clustering:** K-Means, Agglomerative, GMM, DBSCAN, HDBSCAN
- **Churn Prediction:** Gradient Boosting Classifier (86.2% accuracy)
- **CLV Estimation:** Historical + Predicted value model

## 📊 Key Findings

- **4,338 customers** analyzed
- **$8.89M total revenue**
- **26% of customers generate 80% of revenue**
- **Champions segment:** 22% of customers, 65% of revenue
- **At-risk revenue:** $949K from high/critical churn risk customers

## 🛠️ Customization

### Modify Segment Rules
Edit the `map_rfm_segment()` function in `advanced_rfm_segmentation.py`

### Adjust CLV Model
Modify the CLV calculation parameters in Section 12

### Update Marketing Strategies
Edit the `STRATEGIES` dictionary in `streamlit_dashboard.py`

## 📝 License
MIT License - Feel free to use and modify for your projects.
