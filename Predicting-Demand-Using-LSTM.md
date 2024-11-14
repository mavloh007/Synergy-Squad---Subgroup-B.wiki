## Predicting Demand Using LSTM
This page provides a guide on predicting demand using an LSTM (Long Short-Term Memory) neural network in the Store Manager app. The `lstm_prediction` function in this project takes historical demand data for a specific product and variation, preprocesses it, and trains an LSTM model to forecast future demand.

## Function Overview

The function `lstm_prediction` predicts demand for a selected `base_product` and `variation_detail`. It uses an LSTM model with historical data to predict future quantities of the product.

```sh
def lstm_prediction(df, base_product, variation_detail, seq_length=10, epochs=100, batch_size=16)
```

### Parameters:
- **df**: The input DataFrame containing historical demand data.
- **base_product**: The name of the base product to forecast.
- **variation_detail**: Specific variation detail for the selected product.
- **seq_length**: The number of previous time steps used as input for predicting the next value (default is 10).
- **epochs**: Number of training epochs (default is 100).
- **batch_size**: Batch size for training the model (default is 16).

## How the Function Works
### 1. **Data Filtering and Preprocessing**
The function starts by filtering data for the selected `base_product` and `variation_detail`.
Then, it preprocesses the data by:

- **Filtering Quantiles**:
Retains data between the 15th and 85th quantiles of the `Quantity` column to reduce the influence of outliers.
- **Transforming Features**:
`Quantity` and `Price` are transformed using a logarithmic scale to reduce the effect of extreme values. The new columns are `Logged_Qty` and `Logged_Price`.
- **Dropping Unnecessary Columns**:
Irrelevant columns are dropped to focus on the essential features required for training.
- **Scaling the Data**:
MinMaxScaler is applied to normalise Logged_Qty and Logged_Price, improving the model’s training stability.

### **2. Define the LSTM Model**
The LSTM model architecture is defined as follows:


