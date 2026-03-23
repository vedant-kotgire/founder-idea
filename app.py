import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, classification_report, confusion_matrix,
    silhouette_score, mean_absolute_error, mean_squared_error, r2_score
)
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════
st.set_page_config(
    page_title="Student Rental Analytics Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════════════════
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1B4332;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #6B7280;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #2D6A4F;
        margin-bottom: 0.8rem;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1B4332;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6B7280;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════
# DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("student_rental_survey_data.csv")
    return df


@st.cache_data
def preprocess_for_classification(df):
    feature_cols = [
        'age', 'gender', 'city', 'education_level', 'income_source',
        'monthly_budget', 'accommodation_type', 'stay_duration', 'roommate_count',
        'satisfaction_score', 'mattress_preference', 'rental_budget_bin',
        'deposit_tolerance', 'prior_rental_exp', 'food_spend',
        'ownership_mindset', 'relocation_frequency', 'decision_maker',
        'tech_comfort', 'referral_willingness'
    ]

    item_cols = [c for c in df.columns if c.startswith('item_')]
    pain_cols = [c for c in df.columns if c.startswith('pain_')]
    feature_cols += item_cols + pain_cols

    X = df[feature_cols].copy()

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        le_dict[col] = le

    y = df['interest_binary'].values
    return X, y, feature_cols, le_dict


@st.cache_data
def preprocess_for_regression(df):
    feature_cols = [
        'age', 'gender', 'city', 'education_level', 'income_source',
        'monthly_budget', 'accommodation_type', 'stay_duration', 'roommate_count',
        'satisfaction_score', 'mattress_preference', 'deposit_tolerance',
        'prior_rental_exp', 'food_spend', 'ownership_mindset',
        'relocation_frequency', 'decision_maker', 'tech_comfort',
        'referral_willingness'
    ]

    item_cols = [c for c in df.columns if c.startswith('item_')]
    feature_cols += item_cols

    X = df[feature_cols].copy()

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    y = df['max_rental_spend'].values
    return X, y, feature_cols


@st.cache_data
def preprocess_for_clustering(df):
    feature_cols = [
        'age', 'satisfaction_score', 'ownership_mindset', 'tech_comfort',
        'referral_willingness'
    ]

    cat_cols_to_encode = [
        'gender', 'city', 'education_level', 'income_source',
        'monthly_budget', 'accommodation_type', 'stay_duration',
        'roommate_count', 'food_spend', 'relocation_frequency', 'decision_maker'
    ]

    X = df[feature_cols].copy()
    for col in cat_cols_to_encode:
        le = LabelEncoder()
        X[col] = le.fit_transform(df[col].astype(str))

    feature_cols += cat_cols_to_encode

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, X, feature_cols


@st.cache_data
def get_arm_data(df):
    binary_cols = (
        [c for c in df.columns if c.startswith('item_')]
        + [c for c in df.columns if c.startswith('addon_')]
        + [c for c in df.columns if c.startswith('cook_')]
        + [c for c in df.columns if c.startswith('ent_')]
        + [c for c in df.columns if c.startswith('seasonal_')]
        + [c for c in df.columns if c.startswith('pain_')]
        + [c for c in df.columns if c.startswith('color_')]
    )
    basket = df[binary_cols].astype(bool)
    return basket, binary_cols


# ═══════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════
df = load_data()

# ═══════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏠 Student Rental Analytics")
    st.markdown("---")

    page = st.radio(
        "Navigate to",
        ["📊 Overview", "🎯 Classification", "👥 Clustering",
         "🔗 Association Rules", "📈 Regression"],
        index=0
    )

    st.markdown("---")
    st.markdown("### Dataset Summary")
    st.markdown(f"**Respondents:** {len(df):,}")
    st.markdown(f"**Features:** {len(df.columns)}")
    st.markdown(f"**Cities:** {df['city'].nunique()}")

    interested_pct = df['interest_binary'].mean() * 100
    st.markdown(f"**Interested:** {interested_pct:.1f}%")
    st.markdown(f"**Avg Spend:** ₹{df['max_rental_spend'].mean():,.0f}/mo")

    st.markdown("---")
    st.markdown(
        "<small>Built for Vedant's Student Rental Business</small>",
        unsafe_allow_html=True
    )


# ═══════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<p class="main-header">Student Furniture & Appliance Rental — Analytics Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Data-driven decision making for targeting, pricing, and bundling</p>', unsafe_allow_html=True)

    # Top metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Respondents", f"{len(df):,}")
    with c2:
        st.metric("Interested %", f"{interested_pct:.1f}%")
    with c3:
        st.metric("Avg Monthly Spend", f"₹{df['max_rental_spend'].mean():,.0f}")
    with c4:
        st.metric("Median Spend", f"₹{df['max_rental_spend'].median():,.0f}")
    with c5:
        st.metric("Cities Covered", f"{df['city'].nunique()}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Interest distribution
        interest_counts = df['interest_level'].value_counts()
        order = ['Definitely Yes', 'Probably Yes', 'Maybe/Not Sure', 'Probably No', 'Definitely No']
        interest_counts = interest_counts.reindex(order)
        colors = ['#2D6A4F', '#52B788', '#95D5B2', '#E76F51', '#D62828']
        fig = go.Figure(go.Bar(
            x=interest_counts.index, y=interest_counts.values,
            marker_color=colors, text=interest_counts.values,
            textposition='outside'
        ))
        fig.update_layout(
            title="Interest Level Distribution",
            xaxis_title="", yaxis_title="Count",
            height=400, template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # City distribution
        city_counts = df['city'].value_counts().head(10)
        fig = go.Figure(go.Bar(
            x=city_counts.values, y=city_counts.index,
            orientation='h', marker_color='#2D6A4F',
            text=city_counts.values, textposition='outside'
        ))
        fig.update_layout(
            title="Respondents by City",
            xaxis_title="Count", yaxis_title="",
            height=400, template="plotly_white",
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        # Spend distribution
        fig = px.histogram(
            df, x='max_rental_spend', nbins=40,
            title="Max Rental Spend Distribution (₹/month)",
            color_discrete_sequence=['#52B788']
        )
        fig.update_layout(
            xaxis_title="₹ per month", yaxis_title="Count",
            height=400, template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        # Product demand
        item_cols = [c for c in df.columns if c.startswith('item_')]
        item_sums = df[item_cols].sum().sort_values(ascending=True)
        item_labels = [c.replace('item_', '').replace('_', ' ').title() for c in item_sums.index]
        fig = go.Figure(go.Bar(
            x=item_sums.values, y=item_labels,
            orientation='h', marker_color='#E76F51',
            text=item_sums.values, textposition='outside'
        ))
        fig.update_layout(
            title="Product Demand (Items Selected)",
            xaxis_title="Count", yaxis_title="",
            height=400, template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    # Budget by city
    city_spend = df.groupby('city')['max_rental_spend'].agg(['mean', 'median']).sort_values('mean', ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Mean', x=city_spend.index, y=city_spend['mean'], marker_color='#2D6A4F'))
    fig.add_trace(go.Bar(name='Median', x=city_spend.index, y=city_spend['median'], marker_color='#95D5B2'))
    fig.update_layout(
        title="Average vs Median Rental Spend by City",
        barmode='group', height=400, template="plotly_white",
        yaxis_title="₹ per month"
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════
# PAGE: CLASSIFICATION
# ═══════════════════════════════════════════════════
elif page == "🎯 Classification":
    st.markdown('<p class="main-header">Classification — Interest Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict whether a student will be interested in the rental service</p>', unsafe_allow_html=True)

    X, y, feature_cols, le_dict = preprocess_for_classification(df)

    col_set, col_run = st.columns([1, 3])

    with col_set:
        st.markdown("### Settings")
        test_size = st.slider("Test Split %", 15, 40, 25, 5) / 100
        model_choice = st.selectbox("Model", [
            "Random Forest", "Gradient Boosting", "Logistic Regression", "Decision Tree"
        ])

        if model_choice == "Random Forest":
            n_est = st.slider("n_estimators", 50, 500, 200, 50)
            max_d = st.slider("max_depth", 3, 20, 10)
        elif model_choice == "Gradient Boosting":
            n_est = st.slider("n_estimators", 50, 500, 150, 50)
            lr = st.slider("Learning Rate", 0.01, 0.3, 0.1, 0.01)
        elif model_choice == "Logistic Regression":
            c_val = st.slider("C (Regularization)", 0.01, 10.0, 1.0, 0.1)
        else:
            max_d = st.slider("max_depth", 2, 20, 8)

        run_btn = st.button("🚀 Train Model", type="primary", use_container_width=True)

    with col_run:
        if run_btn:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )

            if model_choice == "Random Forest":
                model = RandomForestClassifier(n_estimators=n_est, max_depth=max_d, random_state=42, n_jobs=-1)
            elif model_choice == "Gradient Boosting":
                model = GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr, random_state=42)
            elif model_choice == "Logistic Regression":
                model = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            else:
                model = DecisionTreeClassifier(max_depth=max_d, random_state=42)

            with st.spinner("Training..."):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{acc:.3f}")
            m2.metric("Precision", f"{prec:.3f}")
            m3.metric("Recall", f"{rec:.3f}")
            m4.metric("F1-Score", f"{f1:.3f}")

            st.markdown("---")

            tab1, tab2, tab3, tab4 = st.tabs(["📊 ROC Curve", "🔢 Confusion Matrix", "🌟 Feature Importance", "📋 Classification Report"])

            with tab1:
                if y_proba is not None:
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                    roc_auc = auc(fpr, tpr)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=fpr, y=tpr, mode='lines',
                        name=f'ROC (AUC = {roc_auc:.3f})',
                        line=dict(color='#2D6A4F', width=3)
                    ))
                    fig.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1], mode='lines',
                        name='Random', line=dict(color='gray', dash='dash')
                    ))
                    fig.update_layout(
                        title=f"ROC Curve — {model_choice} (AUC = {roc_auc:.3f})",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        height=450, template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("ROC curve not available for this model configuration.")

            with tab2:
                cm = confusion_matrix(y_test, y_pred)
                fig = px.imshow(
                    cm, text_auto=True,
                    labels=dict(x="Predicted", y="Actual"),
                    x=['Not Interested', 'Interested'],
                    y=['Not Interested', 'Interested'],
                    color_continuous_scale='Greens'
                )
                fig.update_layout(title="Confusion Matrix", height=400)
                st.plotly_chart(fig, use_container_width=True)

            with tab3:
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    feat_imp = pd.DataFrame({
                        'Feature': feature_cols,
                        'Importance': importances
                    }).sort_values('Importance', ascending=True).tail(20)

                    fig = go.Figure(go.Bar(
                        x=feat_imp['Importance'].values,
                        y=[f.replace('_', ' ').title() for f in feat_imp['Feature'].values],
                        orientation='h', marker_color='#2D6A4F',
                        text=[f"{v:.4f}" for v in feat_imp['Importance'].values],
                        textposition='outside'
                    ))
                    fig.update_layout(
                        title=f"Top 20 Feature Importances — {model_choice}",
                        xaxis_title="Importance", yaxis_title="",
                        height=550, template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                elif hasattr(model, 'coef_'):
                    coefs = np.abs(model.coef_[0])
                    feat_imp = pd.DataFrame({
                        'Feature': feature_cols,
                        'Importance': coefs
                    }).sort_values('Importance', ascending=True).tail(20)

                    fig = go.Figure(go.Bar(
                        x=feat_imp['Importance'].values,
                        y=[f.replace('_', ' ').title() for f in feat_imp['Feature'].values],
                        orientation='h', marker_color='#2D6A4F',
                        text=[f"{v:.4f}" for v in feat_imp['Importance'].values],
                        textposition='outside'
                    ))
                    fig.update_layout(
                        title=f"Top 20 Feature Coefficients (Abs) — {model_choice}",
                        xaxis_title="|Coefficient|", yaxis_title="",
                        height=550, template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with tab4:
                report = classification_report(
                    y_test, y_pred,
                    target_names=['Not Interested', 'Interested'],
                    output_dict=True
                )
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)


# ═══════════════════════════════════════════════════
# PAGE: CLUSTERING
# ═══════════════════════════════════════════════════
elif page == "👥 Clustering":
    st.markdown('<p class="main-header">Clustering — Customer Persona Discovery</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Identify natural student segments for targeted bundling and discounts</p>', unsafe_allow_html=True)

    X_scaled, X_raw, feature_cols = preprocess_for_clustering(df)

    col_set, col_run = st.columns([1, 3])

    with col_set:
        st.markdown("### Settings")
        algo = st.selectbox("Algorithm", ["K-Means", "DBSCAN"])

        if algo == "K-Means":
            k = st.slider("Number of Clusters (K)", 2, 8, 4)
        else:
            eps = st.slider("Epsilon (eps)", 0.5, 5.0, 2.0, 0.1)
            min_samp = st.slider("min_samples", 3, 20, 5)

        run_btn = st.button("🚀 Run Clustering", type="primary", use_container_width=True)

    with col_run:
        if run_btn:
            with st.spinner("Clustering..."):
                if algo == "K-Means":
                    model = KMeans(n_clusters=k, random_state=42, n_init=10)
                    labels = model.fit_predict(X_scaled)
                else:
                    model = DBSCAN(eps=eps, min_samples=min_samp)
                    labels = model.fit_predict(X_scaled)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_pct = (labels == -1).sum() / len(labels) * 100

            valid_mask = labels != -1
            if valid_mask.sum() > 0 and n_clusters > 1:
                sil = silhouette_score(X_scaled[valid_mask], labels[valid_mask])
            else:
                sil = 0.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Clusters Found", n_clusters)
            m2.metric("Silhouette Score", f"{sil:.3f}")
            m3.metric("Noise Points", f"{noise_pct:.1f}%")

            df_clust = df.copy()
            df_clust['Cluster'] = labels

            st.markdown("---")

            tab1, tab2, tab3, tab4 = st.tabs(["📊 Elbow / Silhouette", "🗺️ Cluster Scatter", "📋 Cluster Profiles", "📦 Product Preferences"])

            with tab1:
                if algo == "K-Means":
                    k_range = range(2, 9)
                    inertias = []
                    sils = []
                    for ki in k_range:
                        km = KMeans(n_clusters=ki, random_state=42, n_init=10)
                        km_labels = km.fit_predict(X_scaled)
                        inertias.append(km.inertia_)
                        sils.append(silhouette_score(X_scaled, km_labels))

                    fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow method (inertia)", "Silhouette score"))
                    fig.add_trace(go.Scatter(
                        x=list(k_range), y=inertias, mode='lines+markers',
                        marker=dict(color='#2D6A4F', size=10),
                        line=dict(color='#2D6A4F', width=2)
                    ), row=1, col=1)
                    fig.add_trace(go.Scatter(
                        x=list(k_range), y=sils, mode='lines+markers',
                        marker=dict(color='#E76F51', size=10),
                        line=dict(color='#E76F51', width=2)
                    ), row=1, col=2)
                    fig.update_layout(height=400, template="plotly_white", showlegend=False)
                    fig.update_xaxes(title_text="K", row=1, col=1)
                    fig.update_xaxes(title_text="K", row=1, col=2)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Elbow/silhouette analysis is applicable to K-Means. Switch algorithm to see this chart.")

            with tab2:
                pca = PCA(n_components=2, random_state=42)
                X_2d = pca.fit_transform(X_scaled)

                scatter_df = pd.DataFrame({
                    'PC1': X_2d[:, 0], 'PC2': X_2d[:, 1],
                    'Cluster': labels.astype(str),
                    'City': df['city'].values,
                    'Budget': df['monthly_budget'].values
                })

                fig = px.scatter(
                    scatter_df, x='PC1', y='PC2', color='Cluster',
                    hover_data=['City', 'Budget'],
                    title="Clusters in 2D PCA Space",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig.update_layout(height=500, template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)

                ev = pca.explained_variance_ratio_
                st.caption(f"PCA explained variance: PC1 = {ev[0]:.2%}, PC2 = {ev[1]:.2%}, Total = {sum(ev):.2%}")

            with tab3:
                if n_clusters > 0:
                    profile_cols = ['age', 'monthly_budget', 'satisfaction_score', 'ownership_mindset',
                                    'tech_comfort', 'referral_willingness', 'max_rental_spend',
                                    'interest_binary', 'city', 'accommodation_type', 'education_level']

                    available_profile_cols = [c for c in profile_cols if c in df_clust.columns]

                    for ci in sorted(df_clust['Cluster'].unique()):
                        if ci == -1:
                            continue
                        sub = df_clust[df_clust['Cluster'] == ci]
                        st.markdown(f"#### Cluster {ci} — {len(sub)} students ({len(sub)/len(df)*100:.1f}%)")

                        pc1, pc2, pc3, pc4 = st.columns(4)
                        pc1.metric("Avg Age", f"{sub['age'].mean():.1f}")
                        pc2.metric("Avg Spend", f"₹{sub['max_rental_spend'].mean():,.0f}")
                        pc3.metric("Interest Rate", f"{sub['interest_binary'].mean()*100:.1f}%")
                        pc4.metric("Avg Satisfaction", f"{sub['satisfaction_score'].mean():.1f}/5")

                        top_city = sub['city'].mode().iloc[0] if len(sub) > 0 else "N/A"
                        top_accom = sub['accommodation_type'].mode().iloc[0] if len(sub) > 0 else "N/A"
                        top_edu = sub['education_level'].mode().iloc[0] if len(sub) > 0 else "N/A"
                        st.caption(f"Top City: **{top_city}** | Top Accommodation: **{top_accom}** | Top Education: **{top_edu}**")
                        st.markdown("---")

            with tab4:
                if n_clusters > 0:
                    item_cols = [c for c in df.columns if c.startswith('item_')]
                    cluster_items = df_clust.groupby('Cluster')[item_cols].mean()
                    cluster_items.columns = [c.replace('item_', '').replace('_', ' ').title() for c in cluster_items.columns]

                    valid_clusters = [c for c in cluster_items.index if c != -1]
                    cluster_items = cluster_items.loc[valid_clusters]

                    fig = px.imshow(
                        cluster_items.values,
                        x=cluster_items.columns.tolist(),
                        y=[f"Cluster {c}" for c in cluster_items.index],
                        color_continuous_scale='Greens',
                        title="Product Selection Rate by Cluster"
                    )
                    fig.update_layout(height=400, template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════
# PAGE: ASSOCIATION RULE MINING
# ═══════════════════════════════════════════════════
elif page == "🔗 Association Rules":
    st.markdown('<p class="main-header">Association Rule Mining</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Discover which products, preferences, and behaviours are associated together</p>', unsafe_allow_html=True)

    basket, binary_cols = get_arm_data(df)

    col_set, col_run = st.columns([1, 3])

    with col_set:
        st.markdown("### Settings")
        min_sup = st.slider("Min Support", 0.01, 0.30, 0.05, 0.01)
        min_conf = st.slider("Min Confidence", 0.10, 0.90, 0.30, 0.05)
        min_lift = st.slider("Min Lift", 1.0, 5.0, 1.2, 0.1)
        metric_choice = st.selectbox("Sort Rules By", ["lift", "confidence", "support"])
        max_rules = st.slider("Max Rules to Display", 10, 100, 30, 5)

        category_filter = st.multiselect(
            "Filter by Category",
            ["item_", "addon_", "cook_", "ent_", "seasonal_", "pain_", "color_"],
            default=["item_", "addon_"]
        )

        run_btn = st.button("🚀 Mine Rules", type="primary", use_container_width=True)

    with col_run:
        if run_btn:
            with st.spinner("Mining frequent itemsets..."):
                if category_filter:
                    filtered_cols = [c for c in binary_cols if any(c.startswith(p) for p in category_filter)]
                    basket_filtered = basket[filtered_cols]
                else:
                    basket_filtered = basket

                freq_items = apriori(basket_filtered, min_support=min_sup, use_colnames=True)

                if len(freq_items) == 0:
                    st.warning("No frequent itemsets found. Try lowering the minimum support.")
                else:
                    rules = association_rules(freq_items, metric="confidence", min_threshold=min_conf)
                    rules = rules[rules['lift'] >= min_lift]

                    if len(rules) == 0:
                        st.warning("No rules found with these thresholds. Try lowering confidence or lift.")
                    else:
                        rules = rules.sort_values(metric_choice, ascending=False).head(max_rules)

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Frequent Itemsets", len(freq_items))
                        m2.metric("Rules Generated", len(rules))
                        m3.metric(f"Avg {metric_choice.title()}", f"{rules[metric_choice].mean():.3f}")

                        st.markdown("---")

                        tab1, tab2, tab3, tab4 = st.tabs(["📋 Rules Table", "📊 Support vs Confidence", "🔥 Lift Heatmap", "📦 Top Itemsets"])

                        with tab1:
                            display_rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].copy()
                            display_rules['antecedents'] = display_rules['antecedents'].apply(
                                lambda x: ', '.join([i.replace('_', ' ').title() for i in x])
                            )
                            display_rules['consequents'] = display_rules['consequents'].apply(
                                lambda x: ', '.join([i.replace('_', ' ').title() for i in x])
                            )
                            display_rules = display_rules.reset_index(drop=True)
                            display_rules.index += 1

                            st.dataframe(
                                display_rules.style.format({
                                    'support': '{:.4f}',
                                    'confidence': '{:.4f}',
                                    'lift': '{:.3f}'
                                }).background_gradient(subset=['lift'], cmap='Greens'),
                                use_container_width=True,
                                height=500
                            )

                        with tab2:
                            fig = px.scatter(
                                rules, x='support', y='confidence',
                                size='lift', color='lift',
                                color_continuous_scale='Greens',
                                hover_data=['antecedents', 'consequents'],
                                title="Support vs Confidence (size = Lift)"
                            )
                            fig.update_layout(height=500, template="plotly_white")
                            st.plotly_chart(fig, use_container_width=True)

                        with tab3:
                            top_rules = rules.head(15).copy()
                            top_rules['rule'] = top_rules.apply(
                                lambda r: ' → '.join([
                                    ', '.join([i.split('_', 1)[-1].replace('_', ' ') for i in r['antecedents']]),
                                    ', '.join([i.split('_', 1)[-1].replace('_', ' ') for i in r['consequents']])
                                ]), axis=1
                            )

                            fig = go.Figure()
                            fig.add_trace(go.Bar(
                                y=top_rules['rule'].values[::-1],
                                x=top_rules['lift'].values[::-1],
                                orientation='h',
                                marker_color='#2D6A4F',
                                text=[f"{v:.2f}" for v in top_rules['lift'].values[::-1]],
                                textposition='outside'
                            ))
                            fig.update_layout(
                                title="Top Rules by Lift",
                                xaxis_title="Lift", yaxis_title="",
                                height=500, template="plotly_white"
                            )
                            st.plotly_chart(fig, use_container_width=True)

                        with tab4:
                            top_itemsets = freq_items.sort_values('support', ascending=False).head(20).copy()
                            top_itemsets['items'] = top_itemsets['itemsets'].apply(
                                lambda x: ', '.join([i.replace('_', ' ').title() for i in x])
                            )
                            top_itemsets['length'] = top_itemsets['itemsets'].apply(len)

                            fig = go.Figure(go.Bar(
                                x=top_itemsets['support'].values,
                                y=top_itemsets['items'].values,
                                orientation='h',
                                marker_color=['#2D6A4F' if l == 1 else '#52B788' if l == 2 else '#E76F51' for l in top_itemsets['length']],
                                text=[f"{v:.3f}" for v in top_itemsets['support'].values],
                                textposition='outside'
                            ))
                            fig.update_layout(
                                title="Top 20 Frequent Itemsets by Support",
                                xaxis_title="Support", yaxis_title="",
                                height=550, template="plotly_white",
                                yaxis=dict(autorange="reversed")
                            )
                            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════
# PAGE: REGRESSION
# ═══════════════════════════════════════════════════
elif page == "📈 Regression":
    st.markdown('<p class="main-header">Regression — Spending Power Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict how much a student is willing to spend on monthly rental</p>', unsafe_allow_html=True)

    X, y, feature_cols = preprocess_for_regression(df)

    col_set, col_run = st.columns([1, 3])

    with col_set:
        st.markdown("### Settings")
        test_size = st.slider("Test Split %", 15, 40, 25, 5, key="reg_test") / 100
        model_choice = st.selectbox("Model", [
            "Random Forest", "Gradient Boosting", "Linear Regression", "Ridge Regression"
        ], key="reg_model")

        if model_choice == "Random Forest":
            n_est = st.slider("n_estimators", 50, 500, 200, 50, key="rf_reg_n")
            max_d = st.slider("max_depth", 3, 20, 10, key="rf_reg_d")
        elif model_choice == "Gradient Boosting":
            n_est = st.slider("n_estimators", 50, 500, 150, 50, key="gb_reg_n")
            lr = st.slider("Learning Rate", 0.01, 0.3, 0.1, 0.01, key="gb_reg_lr")
        elif model_choice == "Ridge Regression":
            alpha = st.slider("Alpha", 0.1, 100.0, 1.0, 0.1)

        remove_outliers = st.checkbox("Remove outliers (spend > ₹5000)", value=True)
        run_btn = st.button("🚀 Train Model", type="primary", use_container_width=True, key="reg_run")

    with col_run:
        if run_btn:
            X_reg = X.copy()
            y_reg = y.copy()

            if remove_outliers:
                mask = y_reg <= 5000
                X_reg = X_reg[mask]
                y_reg = y_reg[mask]
                st.caption(f"After removing outliers: {len(y_reg)} samples")

            X_train, X_test, y_train, y_test = train_test_split(
                X_reg, y_reg, test_size=test_size, random_state=42
            )

            if model_choice == "Random Forest":
                model = RandomForestRegressor(n_estimators=n_est, max_depth=max_d, random_state=42, n_jobs=-1)
            elif model_choice == "Gradient Boosting":
                model = GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, random_state=42)
            elif model_choice == "Linear Regression":
                model = LinearRegression()
            else:
                model = Ridge(alpha=alpha)

            with st.spinner("Training..."):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1))) * 100

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", f"₹{mae:,.0f}")
            m2.metric("RMSE", f"₹{rmse:,.0f}")
            m3.metric("R² Score", f"{r2:.3f}")
            m4.metric("MAPE", f"{mape:.1f}%")

            st.markdown("---")

            tab1, tab2, tab3, tab4 = st.tabs(["📊 Actual vs Predicted", "📉 Residuals", "🌟 Feature Importance", "📋 Error Distribution"])

            with tab1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=y_test, y=y_pred, mode='markers',
                    marker=dict(color='#2D6A4F', opacity=0.5, size=5),
                    name='Predictions'
                ))
                max_val = max(y_test.max(), y_pred.max())
                fig.add_trace(go.Scatter(
                    x=[0, max_val], y=[0, max_val], mode='lines',
                    line=dict(color='red', dash='dash'), name='Perfect Prediction'
                ))
                fig.update_layout(
                    title="Actual vs Predicted Rental Spend",
                    xaxis_title="Actual (₹)", yaxis_title="Predicted (₹)",
                    height=500, template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)

            with tab2:
                residuals = y_test - y_pred
                fig = make_subplots(rows=1, cols=2, subplot_titles=("Residuals vs Predicted", "Residual Distribution"))
                fig.add_trace(go.Scatter(
                    x=y_pred, y=residuals, mode='markers',
                    marker=dict(color='#E76F51', opacity=0.4, size=4)
                ), row=1, col=1)
                fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
                fig.add_trace(go.Histogram(
                    x=residuals, nbinsx=40, marker_color='#52B788'
                ), row=1, col=2)
                fig.update_layout(height=400, template="plotly_white", showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with tab3:
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    importances = np.abs(model.coef_)
                else:
                    importances = None

                if importances is not None:
                    feat_imp = pd.DataFrame({
                        'Feature': feature_cols,
                        'Importance': importances
                    }).sort_values('Importance', ascending=True).tail(20)

                    fig = go.Figure(go.Bar(
                        x=feat_imp['Importance'].values,
                        y=[f.replace('_', ' ').title() for f in feat_imp['Feature'].values],
                        orientation='h', marker_color='#2D6A4F',
                        text=[f"{v:.4f}" for v in feat_imp['Importance'].values],
                        textposition='outside'
                    ))
                    fig.update_layout(
                        title=f"Top 20 Feature Importances — {model_choice}",
                        xaxis_title="Importance", yaxis_title="",
                        height=550, template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with tab4:
                abs_errors = np.abs(residuals)
                error_bins = pd.cut(abs_errors, bins=[0, 100, 250, 500, 1000, float('inf')],
                                     labels=['< ₹100', '₹100-250', '₹250-500', '₹500-1000', '> ₹1000'])
                error_dist = error_bins.value_counts().sort_index()

                fig = go.Figure(go.Bar(
                    x=error_dist.index.astype(str), y=error_dist.values,
                    marker_color=['#2D6A4F', '#52B788', '#95D5B2', '#E76F51', '#D62828'],
                    text=[f"{v} ({v/len(abs_errors)*100:.1f}%)" for v in error_dist.values],
                    textposition='outside'
                ))
                fig.update_layout(
                    title="Prediction Error Distribution",
                    xaxis_title="Absolute Error Range", yaxis_title="Count",
                    height=400, template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
