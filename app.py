from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = Path(__file__).parent / "models"


@st.cache_resource
def load_clustering_artifacts():
    """Load the fitted RFM scaler, KMeans model, and segment label mapping."""
    scaler = joblib.load(MODELS_DIR / "rfm_scaler.joblib")
    model = joblib.load(MODELS_DIR / "kmeans_model.joblib")
    label_map = joblib.load(MODELS_DIR / "cluster_label_map.joblib")
    return scaler, model, label_map


@st.cache_data
def load_recommendation_artifacts():
    """Load precomputed item recommendations and product catalog."""
    item_recs = joblib.load(MODELS_DIR / "item_recommendations.joblib")
    product_list = joblib.load(MODELS_DIR / "product_list.joblib")
    return item_recs, product_list


def get_recommendations(product_name: str, item_recs: dict, product_list: list, top_n: int = 5):
    """Return matched product name and top_n (product, similarity) recommendations."""
    query = product_name.strip()
    if not query:
        return None, []

    lookup = {name.lower(): name for name in product_list}
    matched = lookup.get(query.lower())

    if matched is None:
        partial = [name for name in product_list if query.lower() in name.lower()]
        if not partial:
            return None, []
        matched = partial[0]

    return matched, item_recs.get(matched, [])[:top_n]


def render_recommendation_module(item_recommendations: dict, product_list: list):
    """Render the Product Recommendation UI tab."""
    st.subheader("🎯 Product Recommendation Module")
    st.write("Select a product to discover the top 5 similar products based on item-based collaborative filtering.")

    product_input = st.selectbox(
        "Select a Product",
        options=product_list,
        index=None,
        placeholder="Type or choose a product...",
    )

    if st.button("Get Recommendations", type="primary"):
        if not product_input:
            st.warning("Please select a product.")
            return

        matched_name, recs = get_recommendations(
            product_input, item_recommendations, product_list, top_n=5
        )
        if not matched_name or not recs:
            st.error("No recommendations found for the selected product.")
            return

        st.success(f"Top 5 recommendations for **{matched_name}**:")

        for rank, (rec_name, score) in enumerate(recs, start=1):
            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"**#{rank}. {rec_name}**")
                col2.metric("Similarity", f"{score:.2f}")


SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent, frequent, and high-spending customers — ideal for loyalty rewards and VIP offers.",
    "Regular": "Steady purchasers with moderate frequency and spend — great candidates for cross-sell campaigns.",
    "Occasional": "Recent or infrequent buyers with lower spend — nurture with personalized follow-ups.",
    "At-Risk": "Haven't purchased in a long time with low frequency and spend — target with win-back promotions.",
}


def predict_customer_segment(
    recency: float, frequency: float, monetary: float, scaler, model, label_map: dict
) -> str:
    """Transform RFM inputs, scale, and predict the customer segment label."""
    rfm_df = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=["Recency", "Frequency", "Monetary"],
    )
    rfm_log = np.log1p(rfm_df)
    rfm_scaled = pd.DataFrame(
        scaler.transform(rfm_log),
        columns=["Recency", "Frequency", "Monetary"],
    )
    cluster_id = int(model.predict(rfm_scaled)[0])
    return label_map[cluster_id]


def render_segmentation_module(scaler, kmeans_model, cluster_label_map: dict):
    """Render the Customer Segmentation UI tab."""
    st.subheader("📊 Customer Segmentation Module")
    st.write("Enter a customer's RFM metrics to predict their behavioral segment.")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    with col2:
        frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=4, step=1)
    with col3:
        monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=1200.0, step=50.0)

    if st.button("Predict Cluster", type="primary"):
        segment = predict_customer_segment(
            recency, frequency, monetary, scaler, kmeans_model, cluster_label_map
        )
        st.success(f"Predicted Customer Segment: **{segment}**")
        if segment in SEGMENT_DESCRIPTIONS:
            st.info(SEGMENT_DESCRIPTIONS[segment])

    with st.expander("ℹ️ Segment Reference Guide (Average RFM Profiles)"):
        reference_df = pd.DataFrame(
            [
                {"Segment": "High-Value", "Avg Recency (days)": 10.4, "Avg Frequency": 14.0, "Avg Monetary": 8290.35},
                {"Segment": "Regular", "Avg Recency (days)": 67.8, "Avg Frequency": 4.2, "Avg Monetary": 1829.55},
                {"Segment": "Occasional", "Avg Recency (days)": 17.1, "Avg Frequency": 2.1, "Avg Monetary": 540.35},
                {"Segment": "At-Risk", "Avg Recency (days)": 179.4, "Avg Frequency": 1.3, "Avg Monetary": 347.61},
            ]
        )
        st.dataframe(reference_df, hide_index=True, use_container_width=True)


def main():
    st.set_page_config(
        page_title="Shopper Spectrum",
        page_icon="🛒",
        layout="wide",
    )

    st.title("🛒 Shopper Spectrum")
    st.caption(
        "E-Commerce Customer Segmentation (RFM + KMeans) & Item-Based Product Recommendations"
    )

    scaler, kmeans_model, cluster_label_map = load_clustering_artifacts()
    item_recommendations, product_list = load_recommendation_artifacts()

    tab_rec, tab_seg = st.tabs(
        ["🎯 Product Recommendation", "📊 Customer Segmentation"]
    )

    with tab_rec:
        render_recommendation_module(item_recommendations, product_list)

    with tab_seg:
        render_segmentation_module(scaler, kmeans_model, cluster_label_map)


if __name__ == "__main__":
    main()
