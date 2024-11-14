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
- **Layers**:
  + Three LSTM layers with 50 units each to capture the temporal dependencies in the demand data.
  + Batch normalisation and dropout layers are added to reduce overfitting and stabilise training.
  + Two dense layers to produce the final forecasted quantity.
- **Compilation**:
  + The model uses the RMSprop optimiser and Mean Absolute Error (MAE) as the loss function.
```sh
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(seq_length, num_features)),
    BatchNormalization(),
    Dropout(0.2),
    LSTM(50, return_sequences=True),
    BatchNormalization(),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    BatchNormalization(),
    Dropout(0.5),
    Dense(25),
    Dropout(0.5),
    Dense(1)
])

optimizer = RMSprop(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mean_absolute_error')
```

### **3. Sequence Data Preparation**
To prepare the data for the LSTM model, the function uses the helper function `create_sequential_data`, which creates sequences of `seq_length` for each sample in the dataset.

Each sequence contains:

- **Features**: Sequence of historical values for the past `seq_length` time steps.
- **Target**: The value of the target variable (`Logged_Qty`) for the time step immediately following each sequence.

```sh
def create_sequential_data(dataset, seq_length, target_variable):
    num_samples = len(dataset) - seq_length
    X_data = np.zeros((num_samples, seq_length, num_features))
    y_data = np.zeros(num_samples)
    
    feature_columns = dataset.drop(columns=[target_variable]).values
    target_column = dataset[target_variable].values
    
    for i in range(num_samples):
        X_data[i] = feature_columns[i:i + seq_length]
        y_data[i] = target_column[i + seq_length]
    
    return X_data, y_data
```

### 4. Train-Test Splits
The data is split into training and testing sets in an 80-20 ratio, with shuffle=False to maintain the temporal order in the data.

```sh
train_data, test_data = train_test_split(lstm, test_size=0.2, shuffle=False)
X_train, y_train = create_sequential_data(train_data, seq_length, target_variable)
X_test, y_test = create_sequential_data(test_data, seq_length, target_variable)
```

### **5. Model Training**
The model is trained on the training data using the specified number of epochs and batch size.

```sh
model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
```

## Making Predictions and Transforming Outputs

### 1. Prediction:
The model makes predictions on the test data.
```sh
predictions = model.predict(X_test)
```
### 2. Inverse Transform:
The predictions are inverse-transformed using the scaler to revert them back to the original scale.
Since the values were log-transformed, they are exponentiated to return to the raw demand values.
```sh
predictions = scaler_qty.inverse_transform(predictions)
predictions_unlogged = np.expm1(predictions).flatten()
y_test = scaler_qty.inverse_transform(y_test.reshape(-1, 1))
y_test_unlogged = np.expm1(y_test)
```
### 3. Store Predictions in DataFrame:
The function then creates a DataFrame `predictions_df` that includes dates, actual quantities, and predicted quantities.
```sh
predicted_data = []
for date, actual, pred in zip(test_dates, y_test_unlogged, predictions_unlogged):
    predicted_data.append({
        'Date': date,
        'Actual Quantity': actual,
        'Predicted Quantity': pred
    })
predictions_df = pd.DataFrame(predicted_data)
```

### Output
The final DataFrame `output_df` contains the original filtered data for the selected product and variation, along with columns for the actual and predicted demand.

```sh
output_df = df_1.merge(predictions_df, on=['Date'], how='left')
return output_df
```

## Summary

The `lstm_prediction` function is atool for demand forecasting within the Store Manager app. By leveraging LSTM's ability to model time dependencies, this function provides accurate predictions of future demand for specific products and variations, aiding in better inventory planning and pricing optimisation.


