"""
================================================================================
ADVANCED RFM CUSTOMER SEGMENTATION - STREAMLIT DASHBOARD
================================================================================
Interactive dashboard for exploring customer segments, churn risk, CLV analysis,
and marketing strategy recommendations.
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="RFM Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a5f;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('customer_segmentation_results.csv')
    return df

# Marketing strategies
STRATEGIES = {
    'Champions': {
        'icon': '🏆',
        'strategy': 'Reward & Retain',
        'description': 'Your best customers who buy often and spend the most',
        'actions': ['VIP loyalty program with exclusive perks', 'Early access to new products', 'Personalized thank you messages', 'Referral program incentives', 'Exclusive member events'],
        'channels': ['Email', 'SMS', 'Direct Mail', 'Personal Account Manager'],
        'budget': 'Medium',
        'expected_roi': 'High retention value'
    },
    'Loyal Customers': {
        'icon': '💎',
        'strategy': 'Upsell & Cross-sell',
        'description': 'Consistent buyers with strong engagement',
        'actions': ['Personalized product recommendations', 'Bundle offers and upgrades', 'Loyalty points program', 'Birthday/anniversary rewards', 'Category expansion suggestions'],
        'channels': ['Email', 'App Notifications', 'Website Personalization'],
        'budget': 'Medium',
        'expected_roi': 'Increased basket size'
    },
    'Potential Loyalists': {
        'icon': '⭐',
        'strategy': 'Convert to Loyal',
        'description': 'Recent customers with good potential',
        'actions': ['Membership/subscription offers', 'First purchase anniversary celebration', 'Category exploration incentives', 'Feedback surveys with rewards', 'Social proof and reviews request'],
        'channels': ['Email', 'Retargeting Ads', 'Social Media'],
        'budget': 'High',
        'expected_roi': 'High conversion potential'
    },
    'New Customers': {
        'icon': '🌟',
        'strategy': 'Onboarding & Engagement',
        'description': 'Recently acquired customers to nurture',
        'actions': ['Welcome email series', 'Second purchase discount', 'Product education content', 'How-to guides and tutorials', 'Customer success check-ins'],
        'channels': ['Email', 'SMS', 'In-app Messages'],
        'budget': 'High',
        'expected_roi': 'Foundation for loyalty'
    },
    'Promising': {
        'icon': '📈',
        'strategy': 'Nurture & Develop',
        'description': 'Engaged customers ready to grow',
        'actions': ['Limited-time promotional offers', 'Free shipping threshold incentives', 'Product review requests', 'Social media engagement', 'Newsletter with valuable content'],
        'channels': ['Email', 'Social Media', 'Content Marketing'],
        'budget': 'Medium',
        'expected_roi': 'Growth trajectory'
    },
    'Need Attention': {
        'icon': '👀',
        'strategy': 'Re-engage',
        'description': 'Above average customers showing decline',
        'actions': ['Win-back campaign', 'Personalized "We miss you" message', 'Special comeback offer', 'Feedback request', 'New product announcements'],
        'channels': ['Email', 'Retargeting', 'Direct Mail'],
        'budget': 'Medium-High',
        'expected_roi': 'Prevent further decline'
    },
    'About to Sleep': {
        'icon': '😴',
        'strategy': 'Wake Up Campaign',
        'description': 'Customers at risk of becoming inactive',
        'actions': ['Time-limited exclusive discount', '"Miss you" personalized message', 'New arrivals showcase', 'Preference update request', 'Re-engagement survey'],
        'channels': ['Email', 'SMS', 'Push Notifications'],
        'budget': 'Medium',
        'expected_roi': 'Reactivation opportunity'
    },
    'At Risk': {
        'icon': '⚠️',
        'strategy': 'Urgent Win-Back',
        'description': 'Previously valuable customers slipping away',
        'actions': ['Aggressive win-back discount', 'Personal outreach call/email', 'Satisfaction survey', 'Problem resolution offer', 'Exclusive comeback package'],
        'channels': ['Email', 'Phone', 'Direct Mail'],
        'budget': 'High',
        'expected_roi': 'Save high-value revenue'
    },
    'Cannot Lose Them': {
        'icon': '🚨',
        'strategy': 'Immediate Recovery',
        'description': 'High-value customers who stopped buying',
        'actions': ['Personal call from manager', 'Exclusive VIP comeback offer', 'Issue investigation & resolution', 'Premium service reinstatement', 'Customized win-back package'],
        'channels': ['Phone', 'Personal Email', 'Direct Mail'],
        'budget': 'Very High',
        'expected_roi': 'Critical revenue protection'
    },
    'Hibernating': {
        'icon': '❄️',
        'strategy': 'Reactivation',
        'description': 'Long-inactive customers',
        'actions': ['Re-introduction campaign', 'Major discount offer', 'Brand refresh communication', 'New product launch announcement', '"A lot has changed" message'],
        'channels': ['Email', 'Retargeting Ads'],
        'budget': 'Low-Medium',
        'expected_roi': 'Low-cost reactivation'
    },
    'Lost': {
        'icon': '👋',
        'strategy': 'Last Attempt',
        'description': 'Customers who haven\'t engaged in a long time',
        'actions': ['Final win-back offer', 'Unsubscribe survey', 'Brand awareness reminder', 'Archive after failed attempt', 'Re-permission request'],
        'channels': ['Email'],
        'budget': 'Low',
        'expected_roi': 'Minimal - focus elsewhere'
    },
    'Others': {
        'icon': '📋',
        'strategy': 'Evaluate & Categorize',
        'description': 'Customers requiring further analysis',
        'actions': ['Deep dive analysis', 'Custom segmentation', 'A/B testing', 'Behavioral tracking'],
        'channels': ['Email', 'Analytics'],
        'budget': 'Low',
        'expected_roi': 'Data gathering'
    }
}

# Color schemes
SEGMENT_COLORS = {
    'Champions': '#8b5cf6',
    'Loyal Customers': '#6366f1',
    'Potential Loyalists': '#3b82f6',
    'New Customers': '#0ea5e9',
    'Promising': '#14b8a6',
    'Need Attention': '#22c55e',
    'About to Sleep': '#84cc16',
    'At Risk': '#eab308',
    'Cannot Lose Them': '#f97316',
    'Hibernating': '#ef4444',
    'Lost': '#dc2626',
    'Others': '#6b7280'
}

CHURN_COLORS = {
    'Low': '#22c55e',
    'Medium': '#eab308',
    'High': '#f97316',
    'Critical': '#ef4444'
}

CLV_COLORS = {
    'Bronze': '#cd7f32',
    'Silver': '#c0c0c0',
    'Gold': '#ffd700',
    'Platinum': '#e5e4e2',
    'Diamond': '#b9f2ff'
}

def main():
    # Load data
    df = load_data()
    
    # Header
    st.markdown('<h1 class="main-header">📊 Customer Segmentation Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced RFM Analysis with Machine Learning • Churn Prediction • CLV Modeling</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/analytics.png", width=80)
        st.title("Navigation")
        
        page = st.radio(
            "Select View",
            ["🏠 Executive Summary", "📊 Segment Analysis", "⚠️ Churn Risk", 
             "💎 CLV Analysis", "🎯 Marketing Strategies", "🔍 Customer Lookup",
             "📈 Advanced Analytics"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### Filters")
        
        # Country filter
        countries = ['All'] + sorted(df['Country'].dropna().unique().tolist())
        selected_country = st.selectbox("Country", countries)
        
        # Segment filter
        segments = ['All'] + sorted(df['Segment'].unique().tolist())
        selected_segment = st.selectbox("Segment", segments)
        
        # CLV filter
        clv_segments = ['All'] + df['CLV_Segment'].dropna().unique().tolist()
        selected_clv = st.selectbox("CLV Tier", clv_segments)
        
        # Apply filters
        filtered_df = df.copy()
        if selected_country != 'All':
            filtered_df = filtered_df[filtered_df['Country'] == selected_country]
        if selected_segment != 'All':
            filtered_df = filtered_df[filtered_df['Segment'] == selected_segment]
        if selected_clv != 'All':
            filtered_df = filtered_df[filtered_df['CLV_Segment'] == selected_clv]
        
        st.markdown("---")
        st.markdown(f"**Showing:** {len(filtered_df):,} customers")
        
    # Main content based on selected page
    if page == "🏠 Executive Summary":
        show_executive_summary(filtered_df, df)
    elif page == "📊 Segment Analysis":
        show_segment_analysis(filtered_df)
    elif page == "⚠️ Churn Risk":
        show_churn_analysis(filtered_df)
    elif page == "💎 CLV Analysis":
        show_clv_analysis(filtered_df)
    elif page == "🎯 Marketing Strategies":
        show_marketing_strategies(filtered_df)
    elif page == "🔍 Customer Lookup":
        show_customer_lookup(df)
    elif page == "📈 Advanced Analytics":
        show_advanced_analytics(filtered_df)


def show_executive_summary(df, full_df):
    """Executive Summary Page"""
    
    # KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    total_customers = len(df)
    total_revenue = df['Monetary'].sum()
    avg_clv = df['Total_CLV'].mean()
    high_risk_pct = len(df[df['Churn_Risk_Category'].isin(['High', 'Critical'])]) / len(df) * 100
    
    with col1:
        st.metric("Total Customers", f"{total_customers:,}", 
                  delta=f"{total_customers/len(full_df)*100:.1f}% of base" if len(df) != len(full_df) else None)
    with col2:
        st.metric("Total Revenue", f"${total_revenue:,.0f}")
    with col3:
        st.metric("Average CLV", f"${avg_clv:,.0f}")
    with col4:
        st.metric("High/Critical Risk", f"{high_risk_pct:.1f}%", delta="customers at risk", delta_color="inverse")
    
    st.markdown("---")
    
    # Main charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Customer Segment Distribution")
        segment_counts = df['Segment'].value_counts().reset_index()
        segment_counts.columns = ['Segment', 'Count']
        segment_counts['Color'] = segment_counts['Segment'].map(SEGMENT_COLORS)
        
        fig = px.pie(segment_counts, values='Count', names='Segment', 
                     color='Segment', color_discrete_map=SEGMENT_COLORS,
                     hole=0.4)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💰 Revenue by Segment")
        revenue_by_segment = df.groupby('Segment')['Monetary'].sum().sort_values(ascending=True).reset_index()
        revenue_by_segment['Color'] = revenue_by_segment['Segment'].map(SEGMENT_COLORS)
        
        fig = px.bar(revenue_by_segment, x='Monetary', y='Segment', orientation='h',
                     color='Segment', color_discrete_map=SEGMENT_COLORS)
        fig.update_layout(showlegend=False, height=400, 
                          xaxis_title="Total Revenue ($)", yaxis_title="")
        fig.update_traces(texttemplate='$%{x:,.0f}', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    
    # Second row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚠️ Churn Risk Overview")
        churn_counts = df['Churn_Risk_Category'].value_counts().reset_index()
        churn_counts.columns = ['Risk Level', 'Count']
        churn_counts['Color'] = churn_counts['Risk Level'].map(CHURN_COLORS)
        
        fig = px.pie(churn_counts, values='Count', names='Risk Level',
                     color='Risk Level', color_discrete_map=CHURN_COLORS)
        fig.update_traces(textposition='inside', textinfo='percent+value')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Revenue Concentration (Pareto)")
        sorted_df = df.sort_values('Monetary', ascending=False).reset_index(drop=True)
        sorted_df['CumulativeRevenue'] = sorted_df['Monetary'].cumsum()
        sorted_df['CumulativePct'] = sorted_df['CumulativeRevenue'] / sorted_df['Monetary'].sum() * 100
        sorted_df['CustomerPct'] = (sorted_df.index + 1) / len(sorted_df) * 100
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sorted_df['CustomerPct'], y=sorted_df['CumulativePct'],
                                  fill='tozeroy', name='Cumulative Revenue',
                                  line=dict(color='#6366f1')))
        fig.add_hline(y=80, line_dash="dash", line_color="red", 
                      annotation_text="80% Revenue Line")
        
        # Find pareto point
        pareto_idx = (sorted_df['CumulativePct'] >= 80).idxmax()
        pareto_pct = sorted_df.loc[pareto_idx, 'CustomerPct']
        fig.add_vline(x=pareto_pct, line_dash="dash", line_color="green",
                      annotation_text=f"{pareto_pct:.1f}% customers")
        
        fig.update_layout(height=350, xaxis_title="% of Customers", 
                          yaxis_title="% of Cumulative Revenue",
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Key Insights
    st.markdown("---")
    st.subheader("🎯 Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        champions = df[df['Segment'] == 'Champions']
        st.metric(
            label="🏆 Champions Impact",
            value=f"{len(champions):,} customers",
            delta=f"{len(champions)/len(df)*100:.1f}% of base"
        )
        st.caption(f"Generate ${champions['Monetary'].sum():,.0f} revenue ({champions['Monetary'].sum()/df['Monetary'].sum()*100:.1f}% of total)")
    
    with col2:
        at_risk = df[df['Churn_Risk_Category'].isin(['High', 'Critical'])]
        st.metric(
            label="⚠️ At-Risk Revenue",
            value=f"{len(at_risk):,} customers",
            delta=f"${at_risk['Monetary'].sum():,.0f} at risk",
            delta_color="inverse"
        )
        st.caption(f"Avg CLV: ${at_risk['Total_CLV'].mean():,.0f}")
    
    with col3:
        diamond = df[df['CLV_Segment'] == 'Diamond']
        st.metric(
            label="💎 Diamond Tier",
            value=f"{len(diamond):,} customers",
            delta=f"Avg CLV: ${diamond['Total_CLV'].mean():,.0f}"
        )
        st.caption(f"Avg Churn Prob: {diamond['Churn_Probability'].mean()*100:.1f}%")


def show_segment_analysis(df):
    """Segment Analysis Page"""
    st.header("📊 Customer Segment Analysis")
    
    # Segment selector
    selected = st.selectbox("Select Segment for Deep Dive", 
                           ['Overview'] + sorted(df['Segment'].unique().tolist()))
    
    if selected == 'Overview':
        # Segment comparison table
        st.subheader("Segment Performance Matrix")
        
        segment_stats = df.groupby('Segment').agg({
            'CustomerID': 'count',
            'Recency': 'mean',
            'Frequency': 'mean',
            'Monetary': ['sum', 'mean'],
            'Total_CLV': 'mean',
            'Churn_Probability': 'mean'
        }).round(2)
        
        segment_stats.columns = ['Customers', 'Avg Recency', 'Avg Frequency', 
                                  'Total Revenue', 'Avg Monetary', 'Avg CLV', 'Avg Churn Prob']
        segment_stats = segment_stats.sort_values('Total Revenue', ascending=False)
        segment_stats['Revenue %'] = (segment_stats['Total Revenue'] / segment_stats['Total Revenue'].sum() * 100).round(1)
        
        st.dataframe(segment_stats.style.format({
            'Customers': '{:,}',
            'Avg Recency': '{:.0f}',
            'Avg Frequency': '{:.1f}',
            'Total Revenue': '${:,.0f}',
            'Avg Monetary': '${:,.0f}',
            'Avg CLV': '${:,.0f}',
            'Avg Churn Prob': '{:.1%}',
            'Revenue %': '{:.1f}%'
        }).background_gradient(subset=['Total Revenue'], cmap='Greens'), 
        use_container_width=True)
        
        # RFM Heatmap
        st.subheader("RFM Score Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            heatmap_data = df.groupby(['R_Score', 'F_Score']).size().unstack(fill_value=0)
            fig = px.imshow(heatmap_data, 
                           labels=dict(x="Frequency Score", y="Recency Score", color="Customers"),
                           color_continuous_scale='YlOrRd',
                           text_auto=True)
            fig.update_layout(title="R vs F Score Heatmap", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            heatmap_data2 = df.groupby(['R_Score', 'M_Score']).size().unstack(fill_value=0)
            fig = px.imshow(heatmap_data2,
                           labels=dict(x="Monetary Score", y="Recency Score", color="Customers"),
                           color_continuous_scale='YlGnBu',
                           text_auto=True)
            fig.update_layout(title="R vs M Score Heatmap", height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        # Deep dive into specific segment
        segment_df = df[df['Segment'] == selected]
        strategy = STRATEGIES.get(selected, STRATEGIES['Others'])
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"""
            ### {strategy['icon']} {selected}
            **{strategy['description']}**
            
            ---
            **Customers:** {len(segment_df):,}  
            **Total Revenue:** ${segment_df['Monetary'].sum():,.0f}  
            **Avg CLV:** ${segment_df['Total_CLV'].mean():,.0f}  
            **Avg Recency:** {segment_df['Recency'].mean():.0f} days  
            **Avg Frequency:** {segment_df['Frequency'].mean():.1f} orders  
            """)
            
            st.markdown(f"""
            <div class="strategy-box">
                <strong>🎯 Strategy:</strong> {strategy['strategy']}<br>
                <strong>💰 Budget:</strong> {strategy['budget']}<br>
                <strong>📈 Expected ROI:</strong> {strategy['expected_roi']}
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # RFM Distribution for segment
            fig = make_subplots(rows=1, cols=3, subplot_titles=('Recency', 'Frequency', 'Monetary'))
            
            fig.add_trace(go.Histogram(x=segment_df['Recency'], name='Recency', 
                                       marker_color='#6366f1'), row=1, col=1)
            fig.add_trace(go.Histogram(x=segment_df['Frequency'], name='Frequency',
                                       marker_color='#22c55e'), row=1, col=2)
            fig.add_trace(go.Histogram(x=segment_df['Monetary'].clip(upper=segment_df['Monetary'].quantile(0.95)),
                                       name='Monetary', marker_color='#f59e0b'), row=1, col=3)
            
            fig.update_layout(height=300, showlegend=False, title_text="RFM Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        # Customer list
        st.subheader(f"Customers in {selected} Segment")
        display_cols = ['CustomerID', 'Recency', 'Frequency', 'Monetary', 'RFM_Score', 
                        'Total_CLV', 'Churn_Risk_Category', 'Country']
        st.dataframe(segment_df[display_cols].head(100).style.format({
            'Monetary': '${:,.0f}',
            'Total_CLV': '${:,.0f}'
        }), use_container_width=True)


def show_churn_analysis(df):
    """Churn Risk Analysis Page"""
    st.header("⚠️ Churn Risk Analysis")
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    risk_levels = ['Low', 'Medium', 'High', 'Critical']
    cols = [col1, col2, col3, col4]
    
    for col, risk in zip(cols, risk_levels):
        count = len(df[df['Churn_Risk_Category'] == risk])
        revenue = df[df['Churn_Risk_Category'] == risk]['Monetary'].sum()
        with col:
            st.metric(
                label=f"{risk} Risk",
                value=f"{count:,}",
                delta=f"${revenue:,.0f} revenue"
            )
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Probability Distribution")
        fig = px.histogram(df, x='Churn_Probability', nbins=50,
                          color_discrete_sequence=['#6366f1'])
        fig.update_layout(xaxis_title="Churn Probability", yaxis_title="Customers")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Churn Risk by Segment")
        churn_by_segment = df.groupby(['Segment', 'Churn_Risk_Category']).size().unstack(fill_value=0)
        churn_by_segment_pct = churn_by_segment.div(churn_by_segment.sum(axis=1), axis=0) * 100
        
        fig = px.bar(churn_by_segment_pct.reset_index(), x='Segment', 
                     y=['Low', 'Medium', 'High', 'Critical'],
                     color_discrete_map=CHURN_COLORS,
                     barmode='stack')
        fig.update_layout(yaxis_title="Percentage", xaxis_tickangle=-45,
                          legend_title="Risk Level")
        st.plotly_chart(fig, use_container_width=True)
    
    # High-risk customers table
    st.subheader("🚨 High-Priority Customers (High/Critical Risk)")
    high_risk = df[df['Churn_Risk_Category'].isin(['High', 'Critical'])].sort_values(
        'Monetary', ascending=False)
    
    display_cols = ['CustomerID', 'Segment', 'Recency', 'Frequency', 'Monetary',
                    'Churn_Risk_Score', 'Churn_Probability', 'Total_CLV']
    
    st.dataframe(high_risk[display_cols].head(50).style.format({
        'Monetary': '${:,.0f}',
        'Total_CLV': '${:,.0f}',
        'Churn_Probability': '{:.1%}',
        'Churn_Risk_Score': '{:.0f}'
    }).background_gradient(subset=['Monetary'], cmap='Greens'), 
    use_container_width=True)
    
    # Churn drivers
    st.subheader("📊 Churn Prediction Drivers")
    feature_importance = pd.DataFrame({
        'Feature': ['Frequency', 'Tenure', 'UniqueProducts', 'Monetary', 
                    'SpendingConsistency', 'AvgItemsPerOrder', 'AvgOrderValue'],
        'Importance': [0.438, 0.432, 0.036, 0.030, 0.027, 0.020, 0.018]
    })
    
    fig = px.bar(feature_importance, x='Importance', y='Feature', orientation='h',
                 color='Importance', color_continuous_scale='Viridis')
    fig.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def show_clv_analysis(df):
    """CLV Analysis Page"""
    st.header("💎 Customer Lifetime Value Analysis")
    
    # CLV tier overview
    st.subheader("CLV Tier Distribution")
    
    clv_stats = df.groupby('CLV_Segment').agg({
        'CustomerID': 'count',
        'Total_CLV': ['mean', 'sum'],
        'Churn_Probability': 'mean'
    }).round(2)
    clv_stats.columns = ['Customers', 'Avg CLV', 'Total CLV', 'Avg Churn Prob']
    
    # Reorder
    tier_order = ['Bronze', 'Silver', 'Gold', 'Platinum', 'Diamond']
    clv_stats = clv_stats.reindex([t for t in tier_order if t in clv_stats.index])
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(clv_stats.reset_index(), x='CLV_Segment', y='Avg CLV',
                     color='CLV_Segment', color_discrete_sequence=['#cd7f32', '#c0c0c0', '#ffd700', '#e5e4e2', '#b9f2ff'])
        fig.update_layout(showlegend=False, title="Average CLV by Tier")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.scatter(df, x='Churn_Probability', y='Total_CLV',
                        color='CLV_Segment', 
                        color_discrete_sequence=['#cd7f32', '#c0c0c0', '#ffd700', '#e5e4e2', '#b9f2ff'],
                        opacity=0.6, hover_data=['CustomerID', 'Segment'])
        fig.update_layout(title="CLV vs Churn Probability",
                         xaxis_title="Churn Probability",
                         yaxis_title="Total CLV ($)")
        st.plotly_chart(fig, use_container_width=True)
    
    # CLV tier cards
    st.subheader("CLV Tier Details")
    cols = st.columns(5)
    
    icons = {'Bronze': '🥉', 'Silver': '🥈', 'Gold': '🥇', 'Platinum': '💫', 'Diamond': '💎'}
    
    for col, tier in zip(cols, tier_order):
        if tier in clv_stats.index:
            stats = clv_stats.loc[tier]
            with col:
                st.metric(
                    label=f"{icons[tier]} {tier}",
                    value=f"${stats['Avg CLV']:,.0f}",
                    delta=f"{stats['Customers']:,.0f} customers"
                )
                st.caption(f"{stats['Avg Churn Prob']*100:.0f}% churn risk")
    
    # Historical vs Predicted CLV
    st.subheader("Historical vs Predicted CLV")
    fig = px.scatter(df, x='Historical_CLV', y='Predicted_CLV',
                    color='Segment', color_discrete_map=SEGMENT_COLORS,
                    opacity=0.6, hover_data=['CustomerID'])
    fig.add_trace(go.Scatter(x=[0, df['Historical_CLV'].max()], 
                             y=[0, df['Historical_CLV'].max()],
                             mode='lines', name='Equal Line',
                             line=dict(dash='dash', color='gray')))
    fig.update_layout(xaxis_title="Historical CLV ($)", yaxis_title="Predicted CLV ($)")
    st.plotly_chart(fig, use_container_width=True)


def show_marketing_strategies(df):
    """Marketing Strategies Page"""
    st.header("🎯 Marketing Strategy Recommendations")
    
    st.markdown("""
    Based on customer segmentation analysis, here are targeted marketing strategies for each segment.
    Select a segment to see detailed recommendations.
    """)
    
    # Segment selector
    segments = sorted(df['Segment'].unique().tolist())
    selected_segments = st.multiselect("Select Segments", segments, default=segments[:3])
    
    for segment in selected_segments:
        strategy = STRATEGIES.get(segment, STRATEGIES['Others'])
        segment_df = df[df['Segment'] == segment]
        
        # Use Streamlit native components instead of raw HTML
        with st.container():
            st.subheader(f"{strategy['icon']} {segment}")
            st.caption(strategy['description'])
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📊 Segment Stats**")
                st.markdown(f"""
                - Customers: {len(segment_df):,}
                - Revenue: ${segment_df['Monetary'].sum():,.0f}
                - Avg CLV: ${segment_df['Total_CLV'].mean():,.0f}
                """)
            
            with col2:
                st.markdown(f"**🎯 Strategy: {strategy['strategy']}**")
                st.markdown(f"""
                - Budget: {strategy['budget']}
                - Expected ROI: {strategy['expected_roi']}
                """)
            
            st.markdown("**📋 Recommended Actions:**")
            for action in strategy['actions']:
                st.markdown(f"- {action}")
            
            st.markdown(f"**📱 Channels:** {', '.join(strategy['channels'])}")
            
            st.divider()
    
    # Budget allocation recommendation
    st.subheader("💰 Recommended Budget Allocation")
    
    budget_data = []
    for segment in segments:
        strategy = STRATEGIES.get(segment, STRATEGIES['Others'])
        segment_df = df[df['Segment'] == segment]
        
        budget_score = {'Very High': 5, 'High': 4, 'Medium-High': 3, 'Medium': 2, 'Low-Medium': 1.5, 'Low': 1}
        score = budget_score.get(strategy['budget'], 2)
        
        budget_data.append({
            'Segment': segment,
            'Customers': len(segment_df),
            'Revenue': segment_df['Monetary'].sum(),
            'Priority Score': score,
            'Suggested Allocation': score * len(segment_df) / 100
        })
    
    budget_df = pd.DataFrame(budget_data)
    budget_df['Allocation %'] = budget_df['Suggested Allocation'] / budget_df['Suggested Allocation'].sum() * 100
    
    fig = px.bar(budget_df.sort_values('Allocation %', ascending=True), 
                 x='Allocation %', y='Segment', orientation='h',
                 color='Segment', color_discrete_map=SEGMENT_COLORS)
    fig.update_layout(showlegend=False, xaxis_title="Budget Allocation %", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


def show_customer_lookup(df):
    """Customer Lookup Page"""
    st.header("🔍 Customer Lookup")
    
    # Search
    search_method = st.radio("Search by", ["Customer ID", "Segment", "CLV Tier", "Churn Risk"])
    
    if search_method == "Customer ID":
        customer_id = st.text_input("Enter Customer ID")
        if customer_id:
            try:
                cust = df[df['CustomerID'] == float(customer_id)]
                if len(cust) > 0:
                    cust = cust.iloc[0]
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("### Customer Profile")
                        st.markdown(f"""
                        **ID:** {cust['CustomerID']:.0f}  
                        **Country:** {cust['Country']}  
                        **Segment:** {cust['Segment']}  
                        **CLV Tier:** {cust['CLV_Segment']}
                        """)
                    
                    with col2:
                        st.markdown("### RFM Metrics")
                        st.markdown(f"""
                        **Recency:** {cust['Recency']:.0f} days  
                        **Frequency:** {cust['Frequency']:.0f} orders  
                        **Monetary:** ${cust['Monetary']:,.0f}  
                        **RFM Score:** {cust['RFM_Score']}
                        """)
                    
                    with col3:
                        st.markdown("### Risk & Value")
                        st.markdown(f"""
                        **Churn Risk:** {cust['Churn_Risk_Category']}  
                        **Churn Probability:** {cust['Churn_Probability']*100:.1f}%  
                        **Total CLV:** ${cust['Total_CLV']:,.0f}  
                        **Strategy:** {cust['Marketing_Strategy']}
                        """)
                    
                    # Strategy recommendation
                    strategy = STRATEGIES.get(cust['Segment'], STRATEGIES['Others'])
                    st.divider()
                    st.markdown("### 🎯 Recommended Actions for this Customer")
                    
                    st.info(f"**Strategy:** {strategy['strategy']}")
                    
                    st.markdown("**Actions:**")
                    for action in strategy['actions'][:3]:
                        st.markdown(f"- {action}")
                    
                    st.markdown(f"**Best Channels:** {', '.join(strategy['channels'][:2])}")
                else:
                    st.warning("Customer not found")
            except:
                st.error("Invalid Customer ID")
    
    elif search_method == "Segment":
        segment = st.selectbox("Select Segment", sorted(df['Segment'].unique()))
        segment_df = df[df['Segment'] == segment]
        st.dataframe(segment_df[['CustomerID', 'Recency', 'Frequency', 'Monetary', 
                                  'Total_CLV', 'Churn_Risk_Category']].head(100))
    
    elif search_method == "CLV Tier":
        tier = st.selectbox("Select CLV Tier", ['Bronze', 'Silver', 'Gold', 'Platinum', 'Diamond'])
        tier_df = df[df['CLV_Segment'] == tier]
        st.dataframe(tier_df[['CustomerID', 'Segment', 'Recency', 'Frequency', 
                              'Monetary', 'Total_CLV']].head(100))
    
    else:
        risk = st.selectbox("Select Risk Level", ['Low', 'Medium', 'High', 'Critical'])
        risk_df = df[df['Churn_Risk_Category'] == risk].sort_values('Monetary', ascending=False)
        st.dataframe(risk_df[['CustomerID', 'Segment', 'Monetary', 'Total_CLV', 
                              'Churn_Probability']].head(100))


def show_advanced_analytics(df):
    """Advanced Analytics Page"""
    st.header("📈 Advanced Analytics")
    
    tab1, tab2, tab3 = st.tabs(["Cohort Analysis", "RFM Trends", "Correlation Analysis"])
    
    with tab1:
        st.subheader("Customer Cohort Analysis")
        
        # Tenure-based cohorts
        df['Tenure_Cohort'] = pd.cut(df['Tenure'], bins=[0, 90, 180, 270, 365, float('inf')],
                                      labels=['0-3 months', '3-6 months', '6-9 months', 
                                              '9-12 months', '12+ months'])
        
        cohort_stats = df.groupby('Tenure_Cohort').agg({
            'CustomerID': 'count',
            'Monetary': 'mean',
            'Frequency': 'mean',
            'Churn_Probability': 'mean'
        }).round(2)
        cohort_stats.columns = ['Customers', 'Avg Revenue', 'Avg Frequency', 'Avg Churn Prob']
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Avg Revenue by Cohort', 'Avg Churn Prob by Cohort'))
        
        fig.add_trace(go.Bar(x=cohort_stats.index, y=cohort_stats['Avg Revenue'],
                            marker_color='#6366f1'), row=1, col=1)
        fig.add_trace(go.Bar(x=cohort_stats.index, y=cohort_stats['Avg Churn Prob'],
                            marker_color='#ef4444'), row=1, col=2)
        
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(cohort_stats.style.format({
            'Customers': '{:,}',
            'Avg Revenue': '${:,.0f}',
            'Avg Frequency': '{:.1f}',
            'Avg Churn Prob': '{:.1%}'
        }), use_container_width=True)
    
    with tab2:
        st.subheader("RFM Score Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter_3d(df.sample(min(1000, len(df))), 
                               x='Recency', y='Frequency', z='Monetary',
                               color='Segment', color_discrete_map=SEGMENT_COLORS,
                               opacity=0.7, hover_data=['CustomerID'])
            fig.update_layout(height=500, title="3D RFM Scatter Plot")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # RFM Score distribution
            fig = px.histogram(df, x='RFM_Sum', nbins=15, color='Churn_Risk_Category',
                              color_discrete_map=CHURN_COLORS)
            fig.update_layout(title="RFM Score Sum Distribution by Churn Risk",
                             xaxis_title="RFM Score Sum (3-15)")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Feature Correlation Analysis")
        
        numeric_cols = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 
                        'Tenure', 'UniqueProducts', 'Total_CLV', 'Churn_Probability']
        available_cols = [c for c in numeric_cols if c in df.columns]
        
        corr_matrix = df[available_cols].corr()
        
        fig = px.imshow(corr_matrix, text_auto='.2f', 
                       color_continuous_scale='RdBu_r',
                       aspect='auto')
        fig.update_layout(title="Feature Correlation Matrix", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Key correlations
        st.markdown("""
        **Key Insights:**
        - Strong positive correlation between Frequency and Monetary (loyal customers spend more)
        - Negative correlation between Recency and CLV (recent customers have higher value)
        - Churn probability inversely correlated with Frequency and Monetary
        """)


if __name__ == "__main__":
    main()