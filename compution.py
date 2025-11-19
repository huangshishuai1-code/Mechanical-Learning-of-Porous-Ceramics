import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import regularizers
scaler = StandardScaler()
# Assuming your data is loaded through a CSV file

data1 = pd.read_csv('data-1-A.csv', encoding='ISO-8859-1')
data2 = pd.read_csv('data-1-B.csv', encoding='ISO-8859-1')
data3 = pd.read_csv('predictions-11.csv', encoding='ISO-8859-1')
data4 = pd.read_csv('predictions-12.csv', encoding='ISO-8859-1')



train_r2 = []
val_r2 = []
train_mse = []
val_mse = []
results = []
train_rmse=[]
val_rmse=[]
train_r=[]
val_r=[]

y_train=  data1.iloc[:, 7].values  # Dependent variable (column 8)

y_val=    data2.iloc[:, 7].values  # Dependent variable (column 8)

train_pred = data3.iloc[:, 0].values  # Dependent variable (column 8)

val_pred =  data4.iloc[:, 0].values  # Dependent variable (column 8)



# Calculate R2 and MSE
train_r2.append(r2_score(y_train, train_pred))
val_r2.append(r2_score(y_val, val_pred))
train_mse.append(mean_squared_error(y_train, train_pred))
val_mse.append(mean_squared_error(y_val, val_pred))

# Calculate RMSE (Root Mean Square Error)
train_rmse.append(np.sqrt(mean_squared_error(y_train, train_pred)))
val_rmse.append(np.sqrt(mean_squared_error(y_val, val_pred)))

# Calculate R (correlation coefficient)
train_r.append(np.corrcoef(y_train, train_pred)[0, 1])
val_r.append(np.corrcoef(y_val, val_pred)[0, 1])

# Save the results of each model
results.append({
    'Train R2': np.mean(train_r2),
    'Val R2': np.mean(val_r2),
    'Train MSE': np.mean(train_mse),
    'Val MSE': np.mean(val_mse),
    'Train RMSE': np.mean(train_rmse),
    'Val RMSE': np.mean(val_rmse),
    'Train R': np.mean(train_r),
    'Val R': np.mean(val_r),
})

results_df = pd.DataFrame(results)
results_df.to_csv('results-1-a.csv', index=False)



