#  Retail Sales Prediction using ANN

An end-to-end machine learning project that forecasts **next-month retail sales for individual products** using an Artificial Neural Network (ANN) built with TensorFlow/Keras, trained on historical retail sales, retail transfers, and warehouse sales data.

---

##  Business Problem

Retail businesses manage a large number of products across different categories and suppliers, and product demand fluctuates over time. Inaccurate demand estimates lead to:

- **Overstocking** → higher inventory holding costs and potential product wastage
- **Understocking** → lost sales and reduced customer satisfaction

A reliable way to forecast future product demand from historical sales data helps businesses plan inventory and purchasing more effectively.

##  Objectives

- Build an ANN-based regression model to predict future retail sales at the individual product level
- Improve demand forecasting using historical sales and product movement information
- Support inventory planning and procurement decisions
- Reduce unnecessary inventory costs caused by overstocking
- Improve product availability through timely replenishment

---

##  Dataset

Monthly product-level records with the following fields:

| Column | Description |
|---|---|
| `YEAR`, `MONTH` | Period of the record |
| `ITEM CODE` | Unique product identifier |
| `ITEM DESCRIPTION` | Product name |
| `ITEM TYPE` | Product category |
| `SUPPLIER` | Supplier of the product |
| `RETAIL SALES` | Units sold at retail (**target variable**, shifted to next month) |
| `RETAIL TRANSFERS` | Units transferred to retail |
| `WAREHOUSE SALES` | Units sold from the warehouse |

---

##  Project Workflow

1. **Data Understanding & EDA**
   - Checked data types, missing values, duplicates, and negative values (returns/adjustments)
   - Analysed the sales distribution (zero-inflation and right skew), monthly trends, seasonality, and sales by item type
   - Plotted a correlation matrix of numeric features

2. **Data Preprocessing & Feature Engineering**
   - Converted numeric columns and aggregated duplicate Year–Month–Item records
   - Sorted records chronologically per item
   - **Cyclical month encoding** (`MONTH_SIN`, `MONTH_COS`)
   - **Lag features** for retail sales (t-1, t-2, t-3, t-12), plus lagged retail transfers and warehouse sales
   - **Rolling means** (3-month and 6-month) computed on shifted sales to avoid leakage
   - **Chronological train/validation split**: the last 6 months are held out for validation, which prevents look-ahead bias

3. **Preprocessing Pipeline (scikit-learn `ColumnTransformer`)**
   - Numeric features: constant imputation with missing-value indicators + `RobustScaler`
   - Low-cardinality categorical (`ITEM TYPE`): imputation + `OneHotEncoder`
   - High-cardinality categorical (`SUPPLIER`, `ITEM CODE`): imputation + `TargetEncoder`

4. **Modelling**
   - Ridge Regression pipeline as a baseline
   - ANN (Keras `Sequential`) baseline, then tuned for better generalisation

5. **Hyperparameter Tuning (Optuna)**
   - Tuned number of layers, units, activations, dropout, L2 regularisation, batch normalisation, optimizer, learning rate, weight decay, and batch size
   - Used `EarlyStopping` and `ReduceLROnPlateau` on validation R²

6. **Final Model**
   - Architecture: `Dense(48, swish)` → `Dropout(0.2)` → `Dense(32, relu)` → `Dropout(0.45)` → `Dense(1, linear)`
   - Optimizer: AdamW with L2 regularisation
   - Predictions clipped at zero, since sales cannot be negative

---

##  Results

Evaluated on the held-out last 6 months of data:

| Metric | Score |
|---|---|
| RMSE | _add your value_ |
| MAE | _add your value_ |
| R² | _add your value_ |

---

## Tech Stack

- **Language:** Python
- **Data:** Pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn
- **ML / Preprocessing:** Scikit-learn
- **Deep Learning:** TensorFlow / Keras
- **Hyperparameter Tuning:** Optuna
- **Model Persistence:** Joblib, Keras `.keras` format

---

##  Repository Structure

```
├── Retail_Sales_Prediction.ipynb   # Full analysis, modelling and tuning
├── retail.keras                    # Trained ANN model
├── preprocessor.joblib             # Fitted preprocessing pipeline
├── requirements.txt
└── README.md
```

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook Retail_Sales_Prediction.ipynb
```

### Using the saved model

```python
import joblib
from tensorflow.keras.models import load_model

preprocessor = joblib.load("preprocessor.joblib")
model = load_model("retail.keras")

# X_new must contain the same feature columns used during training
X_processed = preprocessor.transform(X_new)
predictions = model.predict(X_processed).flatten().clip(min=0)
```

---

##  Key Takeaways

- Time-aware feature engineering (lags, rolling means, cyclical month encoding) captures demand patterns and seasonality
- A chronological split gives a realistic estimate of forecasting performance
- Regularisation (dropout, L2, early stopping) and Optuna tuning help the ANN generalise on tabular data

##  Future Improvements

- Compare against gradient boosting models (LightGBM, XGBoost)
- Add holiday and promotional features
- Deploy as an interactive Streamlit app
- Forecast multiple months ahead

---

## 👤 Author

**Your Name** · [LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
