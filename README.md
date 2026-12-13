# 🛒 Shopper Spectrum: Customer Segmentation & Product Recommendations

An end-to-end E-Commerce analytics and machine learning project that uncovers customer purchasing behavior using **RFM (Recency, Frequency, Monetary) Clustering** and powers personalized **Item-Based Collaborative Filtering** product recommendations through an interactive **Streamlit** web application.

---

## 📌 Project Overview

Online retail businesses generate massive volumes of transaction data daily. **Shopper Spectrum** transforms raw transaction logs into actionable insights and real-time predictions for:

- **Targeted Marketing Campaigns** tailored to customer value and engagement
- **Personalized Product Recommendations** to increase cross-sell and basket size
- **Customer Retention Programs** by identifying at-risk shoppers early
- **Inventory & Pricing Optimization** driven by demand patterns

---

## ✨ Key Features

### 1. Data Cleaning & Exploratory Data Analysis (`notebooks/shopper_spectrum_analysis.ipynb`)
- Cleaned **541,909** raw transactions down to **392,692** valid records across **4,338** customers, **18,532** invoices, and **3,858** unique products (`2022-12-01` to `2023-12-09`).
- Removed missing `CustomerID` records, exact duplicates, cancelled invoices (`InvoiceNo` starting with `'C'`), and non-positive `Quantity` / `UnitPrice` entries.
- Visualized country-level revenue & transaction volume, top-selling products, monthly/weekly/hourly purchase trends, and raw vs. `log1p` spend distributions.

### 2. RFM Feature Engineering & Customer Segmentation
- Engineered customer-level **Recency** (days since last purchase), **Frequency** (unique invoices), and **Monetary** (total spend) metrics.
- Applied `np.log1p` transformation and `StandardScaler` normalization to address right-skewness.
- Evaluated cluster counts (`k = 2..8`) using the **Elbow Method** and **Silhouette Score**, and compared **KMeans**, **Agglomerative Clustering**, and **DBSCAN**.
- Trained **KMeans (`k = 4`, Silhouette `0.3357`)** to classify customers into four actionable segments:
  - **High-Value:** Recent, frequent, high-spending customers
  - **Regular:** Steady purchasers with moderate frequency and spend
  - **Occasional:** Recent or infrequent buyers with lower spend
  - **At-Risk:** Customers who have not purchased in a long time with low frequency and spend

### 3. Item-Based Collaborative Filtering Recommender
- Built a `4,338 × 3,858` `CustomerID × Description` purchase matrix.
- Computed item-to-item **Cosine Similarity** across all products and visualized a similarity heatmap for the top 15 products.
- Exported lightweight precomputed top-N similarity artifacts for fast real-time inference.

### 4. Interactive Streamlit Web App (`app.py`)
- **🎯 Product Recommendation Tab:** Searchable dropdown of all `3,858` products that returns the **top 5 most similar products** with cosine similarity scores in styled cards.
- **📊 Customer Segmentation Tab:** Accepts `Recency` (days), `Frequency` (purchases), and `Monetary` (total spend) inputs to predict the customer's segment in real time, complete with an expandable **Segment Reference Guide**.

---

## 📁 Project Structure

```text
├── app.py                                   # Streamlit web application
├── notebooks/
│   └── shopper_spectrum_analysis.ipynb      # EDA, RFM clustering & collaborative filtering notebook
├── models/
│   ├── rfm_scaler.joblib                    # Fitted StandardScaler for log1p RFM features
│   ├── kmeans_model.joblib                  # Trained KMeans (k=4) clustering model
│   ├── cluster_label_map.joblib             # Mapping from cluster IDs to segment labels
│   ├── item_recommendations.joblib          # Precomputed top-10 similar items per product
│   └── product_list.joblib                  # Sorted catalog of 3,858 product names
├── online_retail.csv                        # Raw dataset (excluded from Git via .gitignore)
└── .gitignore
```

---

## 🚀 Getting Started

### 1. Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib nbformat ipykernel
```

### 3. Run the Analysis Notebook (Optional)
Open `notebooks/shopper_spectrum_analysis.ipynb` in Jupyter / VS Code and run all cells to regenerate the analysis plots and `models/` artifacts.

### 4. Launch the Streamlit App
```powershell
streamlit run app.py
```

---

## 🛠️ Tech Stack
- **Data & ML:** Python, Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit
