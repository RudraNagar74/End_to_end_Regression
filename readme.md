# Customer Spend Prediction (60-Day Horizon)

This project predicts how much a customer is likely to spend in the next 60 days based on recent purchasing behavior. It uses retail transaction data, converts it into meaningful customer-level features, trains regression models, and serves predictions through a Streamlit web application.

---

## Project Objective

The goal is to estimate future customer spend to help businesses:
- Identify high-value customers
- Plan targeted marketing campaigns
- Improve customer retention strategies
- Support revenue forecasting and CLV analysis

---

## Dataset

The project uses the **Online Retail Dataset** from the UCI Machine Learning Repository.

### Cleaning and Preprocessing
- Removed rows with missing `CustomerID`
- Removed negative values in `Quantity` and `UnitPrice`
- Removed cancelled invoices (`InvoiceNo` starting with `C`)
- Converted `InvoiceDate` to datetime
- Created `TotalPrice = Quantity × UnitPrice`

---

## Feature Engineering

Customer behavior is captured using RFM-style features:

| Feature | Description |
|-------|-------------|
| Recency | Days since the customer’s last purchase |
| Frequency_log | Log-transformed number of purchases |
| Monetary_log | Log-transformed total spend |

Log transformation reduces skew and stabilizes model training.

---

## Machine Learning Pipeline

1. Load and clean raw transaction data  
2. Aggregate transactions at the customer level  
3. Generate RFM-based features  
4. Train-test split  
5. Scale features using `MinMaxScaler`  
6. Train regression models  
7. Evaluate using RMSE and MAE  
8. Save trained model and scaler  
9. Deploy predictions via Streamlit  

---

## Models Used

- **Linear Regression** (baseline)
- **Random Forest Regressor**
- **Gradient Boosting Regressor** (final model)

Tree-based ensemble models are used to capture non-linear relationships in customer behavior.

---

## Model Evaluation

The following metrics are used:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

Train vs test prediction plots are used to detect overfitting and assess generalization.

---

## Web Application

A Streamlit application provides an interactive interface for predictions.

### Inputs
- Recency (days)
- Purchase frequency (last 60 days)
- Total spend (last 60 days)

### Output
- Predicted customer spend for the next 60 days

The app loads the trained model and scaler from disk for inference.

---

## Project Structure

```
.
├── ML.ipynb              # Data processing, feature engineering, model training
├── app.py                # Streamlit application
├── model.pkl             # Trained regression model
├── scaler.pkl            # Fitted MinMaxScaler
├── README.md             # Project documentation
```

---

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

---

## Use Cases

- Customer lifetime value estimation
- Targeted marketing campaigns
- Customer segmentation
- Retention and churn analysis
- Revenue forecasting

---

## Future Enhancements

- Add XGBoost or CatBoost for improved performance
- Introduce time-based validation
- Add SHAP for model explainability
- Deploy using Docker or cloud platforms
- Extend to full CLV modeling using BG/NBD and Gamma-Gamma models

---

## Conclusion

This project demonstrates a complete machine learning workflow from raw retail transactions to a deployed prediction system. It is suitable for hackathons, academic projects, and portfolio presentations focused on machine learning and data science.
