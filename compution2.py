import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import mean_absolute_error
def mean_absolute_relative_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))
# Assuming the data has been loaded
data1 = pd.read_csv('data-3-A.csv', encoding='ISO-8859-1')
data2 = pd.read_csv('data-3-B.csv', encoding='ISO-8859-1')
data3 = pd.read_csv('predictions-3-a.csv', encoding='ISO-8859-1')
data4 = pd.read_csv('predictions-3-b.csv', encoding='ISO-8859-1')

# Extract the predicted results for each column
train_preds = data3.iloc[:, :9].values  # Five models' training predictions (5 columns)
val_preds = data4.iloc[:, :9].values    # Five models' training predictions (5 columns)

# Target value (dependent variable)
y_train = data1.iloc[:, 7].values  # Dependent variable (column 8)
y_val = data2.iloc[:, 7].values    # Dependent variable (column 8)

# Used to save metrics for each model
results = []

# Evaluate each model
for i in range(9):
    # Obtain the prediction results of the current model
    train_pred = train_preds[:, i]
    val_pred = val_preds[:, i]

    # Calculate R2 and MSE
    train_r2=(r2_score(y_train, train_pred))
    val_r2=(r2_score(y_val, val_pred))
    train_mse=(mean_squared_error(y_train, train_pred))
    val_mse=(mean_squared_error(y_val, val_pred))

    # Calculate RMSE (Root Mean Square Error)
    train_rmse=(np.sqrt(mean_squared_error(y_train, train_pred)))
    val_rmse=(np.sqrt(mean_squared_error(y_val, val_pred)))

    # Calculate the MAE of the training and validation sets
    train_MAE=(mean_absolute_error(y_train, train_pred))
    val_MAE=(mean_absolute_error(y_val, val_pred))

    # Calculate the MARE of the training and validation sets
    train_MARE=(mean_absolute_relative_error(y_train, train_pred))
    val_MARE=(mean_absolute_relative_error(y_val, val_pred))

    # Save the results of each model
    results.append({
        'Train R2': train_r2,
        'Test R2': val_r2,
        'Train MSE': train_mse,
        'Test MSE': val_mse,
        'Train RMSE': train_rmse,
        'Test RMSE': val_rmse,
        'Train MAE': train_MAE,
        'Test MAE': val_MAE,
        'Train MARE': np.mean(train_MARE),
        'Test MARE': np.mean(val_MARE),
    })

# Convert the results to DataFrame
results_df = pd.DataFrame(results)

# Save results to CSV 文件
results_df.to_csv('results-3-a.csv', index=False)

# View results
print(results_df)
