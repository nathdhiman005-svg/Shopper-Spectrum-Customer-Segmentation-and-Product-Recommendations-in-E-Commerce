# Shopper Spectrum — Implementation Plan

> [!NOTE]
> Tracked phase-by-phase implementation plan based on [Project Title.docx](file:///d:/Projects/Shopper%20Spectrum%20Customer%20Segmentation%20and%20Product%20Recommendations%20in%20E-Commerce/Project%20Title.docx). Each step will be checked off as it is completed.

---

## Phase 1: Environment Setup & Dataset Exploration
- [ ] **1.1 Verify Environment & Structure:** Check installed Python packages (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `streamlit`, `joblib`) and organize workspace folders (`notebooks/`, `models/`, `app.py`).
- [ ] **1.2 Load & Inspect Schema:** Read [online_retail.csv](file:///d:/Projects/Shopper%20Spectrum%20Customer%20Segmentation%20and%20Product%20Recommendations%20in%20E-Commerce/online_retail.csv) and inspect row/column counts, data types, and sample records.
- [ ] **1.3 Data Quality Audit:** Quantify missing values (`CustomerID`, `Description`), duplicate rows, cancelled invoices (`InvoiceNo` starting with `'C'`), and non-positive `Quantity` or `UnitPrice` records.

---

## Phase 2: Data Preprocessing & Cleaning
- [ ] **2.1 Remove Missing IDs & Duplicates:** Drop rows with missing `CustomerID` and remove exact duplicate transactions.
- [ ] **2.2 Filter Invalid Transactions:** Exclude cancelled invoices (`InvoiceNo` starting with `'C'`) and rows where `Quantity <= 0` or `UnitPrice <= 0`.
- [ ] **2.3 Type & Feature Prep:** Parse `InvoiceDate` to datetime, normalize product `Description` whitespace/casing, compute `TotalAmount = Quantity * UnitPrice`, and verify post-cleaning row counts.

---

## Phase 3: Exploratory Data Analysis (EDA)
- [ ] **3.1 Geographic Analysis:** Analyze transaction volume and total revenue by `Country` and visualize top markets.
- [ ] **3.2 Product & Time Trends:** Identify top-selling products (by quantity and revenue) and plot purchase trends over time (monthly/daily/hourly).
- [ ] **3.3 Monetary Distributions:** Inspect transaction-level and customer-level spend distributions to understand skewness and outliers.

---

## Phase 4: RFM Feature Engineering & Customer Clustering
- [ ] **4.1 Compute RFM Metrics:** Calculate per-customer `Recency` (days since last purchase relative to max `InvoiceDate`), `Frequency` (transaction count), and `Monetary` (total spend), then plot RFM distributions.
- [ ] **4.2 Scale RFM Features:** Apply transformation/standardization (`StandardScaler`) to RFM values and save the fitted scaler for inference.
- [ ] **4.3 Cluster Count & Algorithm Selection:** Plot the Elbow Curve (inertia) and Silhouette Scores across candidate $k$ values, and compare clustering algorithms (KMeans, Hierarchical, DBSCAN).
- [ ] **4.4 Train & Label Segments:** Fit the best-performing clustering model, inspect cluster RFM averages, and map clusters to **High-Value**, **Regular**, **Occasional**, and **At-Risk**.
- [ ] **4.5 Visualize & Export Model:** Create 2D/3D RFM cluster plots and cluster profile summaries, then serialize the final model and label mapping.

---

## Phase 5: Product Recommendation System (Collaborative Filtering)
- [ ] **5.1 Build Interaction Matrix:** Create the `CustomerID` × `Description` pivot table from cleaned purchase data.
- [ ] **5.2 Compute Similarity Matrix:** Calculate item-to-item cosine similarity and visualize a similarity heatmap for top products.
- [ ] **5.3 Implement & Export Recommender:** Write and test a `recommend_products(product_name, top_n=5)` helper (with clean handling for unknown/partial names) and save the similarity/product artifacts.

---

## Phase 6: Notebook Finalization & Artifact Verification
- [ ] **6.1 Polish Python Notebook:** Ensure all EDA plots, RFM analysis, clustering evaluation metrics, and recommendation checks are well-commented, cleanly structured, and run top-to-bottom without errors.
- [ ] **6.2 Verify Saved Artifacts:** Test loading the saved scaler, clustering model, segment label map, and similarity artifacts in a standalone check.

---

## Phase 7: Streamlit Web Application
- [ ] **7.1 Scaffold App & Caching:** Create `app.py` with page layout, module navigation, and cached artifact loading (`@st.cache_resource` / `@st.cache_data`).
- [ ] **7.2 Product Recommendation Module:** Add product name input, **Get Recommendations** button, and styled list/card output for the top 5 similar products.
- [ ] **7.3 Customer Segmentation Module:** Add numeric inputs for `Recency` (days), `Frequency`, and `Monetary`, a **Predict Cluster** button, and clear segment label display.
- [ ] **7.4 End-to-End Testing & Polish:** Run the Streamlit app locally, test edge cases (unrecognized product names, boundary RFM values), and refine UI text/layout.
