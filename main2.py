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
data = pd.read_csv('data-1-A.csv', encoding='ISO-8859-1')
data2 = pd.read_csv('data-1-B.csv', encoding='ISO-8859-1')



# X: First six columns, y: 8th column
X = data.iloc[:, :6].values  # independent variable
y = data.iloc[:, 7].values  # Dependent variable (column 8)

X = scaler.fit_transform(X)


X_test = data2.iloc[:, :6].values  # independent variable
X_test= scaler.fit_transform(X_test)


# Assuming you already have a trained model named model_trained
model_trained = xgb.XGBRegressor()
model_trained.load_model('xgboost_model.json')  # Load the trained XGBoost model

# Custom loss function, combining MSE and MLP gradients with the gradient difference of the training model
def custom_loss(y_true, y_pred, model_trained, X, alpha=0.0001):
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))  #MSE loss

    # Obtain the prediction results of the trained model for X
    trained_preds = model_trained.predict(X)

    # Calculate the gradient of MLP and training model output
    with tf.GradientTape() as tape:
        tape.watch(y_pred)
        model_output = y_pred
    grads_mlp = tape.gradient(model_output, y_pred)

    trained_preds_tensor = tf.convert_to_tensor(trained_preds, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(trained_preds_tensor)
        model_output_trained = trained_preds_tensor
    grads_trained = tape.gradient(model_output_trained, trained_preds_tensor)

    # Calculate the square of the gradient difference as part of the loss
    grad_diff = tf.reduce_mean(tf.square(grads_mlp - grads_trained))

    # Total loss: weighted sum of MSE and gradient difference
    total_loss = mse_loss + alpha * grad_diff
    return total_loss

n_splits=10
# 10-fold cross-validation
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Store the error of each fold
fold_results = []

# Define MLP model
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(5, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(5, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # # tf.keras.layers.Dense(100, activation='relu'),
        # tf.keras.layers.Dense(80, activation='relu'),
        # # tf.keras.layers.Dense(20, activation='relu'),
        # # tf.keras.layers.Dense(5, activation='relu'),
        # tf.keras.layers.Dense(40, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # tf.keras.layers.Dense(10, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(1)  # Output layer, predicting a continuous value
    ])

    model.compile(optimizer='adam', loss=lambda y_true, y_pred: custom_loss(y_true, y_pred, model_trained, X))
    return model

train_r2 = []
val_r2 = []
train_mse = []
val_mse = []
predictions=[]
predictions2=[]
# Ten fold cross validation
for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Training fold {fold + 1}")

    # Split training and validation sets
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Create a new model
    model = build_model()

    # train the model
    model.fit(X_train, y_train, epochs=20000, batch_size=32,verbose=0)

    # Make predictions on the training and validation sets
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # Calculate R2 and MSE
    train_r2.append(r2_score(y_train, train_pred))
    val_r2.append(r2_score(y_val, val_pred))
    train_mse.append(mean_squared_error(y_train, train_pred))
    val_mse.append(mean_squared_error(y_val, val_pred))

    predictions.append(  model.predict(X))
    predictions2.append(model.predict(X_test))

fold_results.append({
    'Train R2': np.mean(train_r2),
    'Val R2': np.mean(val_r2),
    'Train MSE': np.mean(train_mse),
    'Val MSE': np.mean(val_mse),
    'Train R2 Std': np.std(train_r2),
    'Val R2 Std': np.std(val_r2),
    'Train MSE Std': np.std(train_mse),
    'Val MSE Std': np.std(val_mse),
})

# Display the results of all folds
fold_results_df = pd.DataFrame(fold_results)
print(fold_results_df)
# Save results_df to CSV file
# Predicting the entire dataset

# Flatten the arrays of predictions and predictions 2, and convert the three-dimensional array (10, 60, 1) into a two-dimensional array (60, 10)
predictions_flat = np.array(predictions).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)
predictions2_flat = np.array(predictions2).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)

# Create a DataFrame
predictions_df = pd.DataFrame(predictions_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])  # Name each column
predictions_df2 = pd.DataFrame(predictions2_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])

# Save predictions_df to CSV file
predictions_df.to_csv('predictions-1-a.csv', index=False)  # index=False Used to not save row indexes
predictions_df2.to_csv('predictions-1-b.csv', index=False)  # index=False Used to not save row indexes

fold_results_df.to_csv('results-1-a.csv', index=False)

# Save the model as a. h5 file
model.save('my_model1.h5')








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
data = pd.read_csv('data-2-A.csv', encoding='ISO-8859-1')
data2 = pd.read_csv('data-2-B.csv', encoding='ISO-8859-1')



# X: First six columns, y: 8th column
X = data.iloc[:, :6].values  # Dependent variable 
y = data.iloc[:, 7].values  # Dependent variable (column 8)

X = scaler.fit_transform(X)


X_test = data2.iloc[:, :6].values  # Dependent variable
X_test= scaler.fit_transform(X_test)


# Assuming you already have a trained model named model_trained
model_trained = xgb.XGBRegressor()
model_trained.load_model('xgboost_model.json')  # Load the trained XGBoost model

# Custom loss function, combining MSE and MLP gradients with the gradient difference of the training model
def custom_loss(y_true, y_pred, model_trained, X, alpha=0.0001):
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))  # MSE loss

    # Obtain the prediction results of the trained model for X
    trained_preds = model_trained.predict(X)

    # Calculate the gradient of MLP and training model output
    with tf.GradientTape() as tape:
        tape.watch(y_pred)
        model_output = y_pred
    grads_mlp = tape.gradient(model_output, y_pred)

    trained_preds_tensor = tf.convert_to_tensor(trained_preds, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(trained_preds_tensor)
        model_output_trained = trained_preds_tensor
    grads_trained = tape.gradient(model_output_trained, trained_preds_tensor)

    # Calculate the square of the gradient difference as part of the loss
    grad_diff = tf.reduce_mean(tf.square(grads_mlp - grads_trained))

    # Total loss: weighted sum of MSE and gradient difference
    total_loss = mse_loss + alpha * grad_diff
    return total_loss

n_splits=10
# 10-fold cross-validation
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Store the error of each fold
fold_results = []

# Define MLP model
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(5, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # # tf.keras.layers.Dense(100, activation='relu'),
        # tf.keras.layers.Dense(80, activation='relu'),
        # # tf.keras.layers.Dense(20, activation='relu'),
        # # tf.keras.layers.Dense(5, activation='relu'),
        # tf.keras.layers.Dense(40, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # tf.keras.layers.Dense(10, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(1)  # Output layer, predicting a continuous value
    ])

    model.compile(optimizer='adam', loss=lambda y_true, y_pred: custom_loss(y_true, y_pred, model_trained, X))
    return model

train_r2 = []
val_r2 = []
train_mse = []
val_mse = []
predictions=[]
predictions2=[]
# Ten fold cross validation
for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Training fold {fold + 1}")

    # Split training and validation sets
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Create a new model
    model = build_model()

    # train the model
    model.fit(X_train, y_train, epochs=20000, batch_size=32,verbose=0)

    # Make predictions on the training and validation sets
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # Calculate R2 and MSE
    train_r2.append(r2_score(y_train, train_pred))
    val_r2.append(r2_score(y_val, val_pred))
    train_mse.append(mean_squared_error(y_train, train_pred))
    val_mse.append(mean_squared_error(y_val, val_pred))

    predictions.append(  model.predict(X))
    predictions2.append(model.predict(X_test))

fold_results.append({
    'Train R2': np.mean(train_r2),
    'Val R2': np.mean(val_r2),
    'Train MSE': np.mean(train_mse),
    'Val MSE': np.mean(val_mse),
    'Train R2 Std': np.std(train_r2),
    'Val R2 Std': np.std(val_r2),
    'Train MSE Std': np.std(train_mse),
    'Val MSE Std': np.std(val_mse),
})

# Display the results of all folds
fold_results_df = pd.DataFrame(fold_results)
print(fold_results_df)
# Save results_df to CSV file
# Predicting the entire dataset

# Flatten the arrays of predictions and predictions 2, and convert the three-dimensional array (10, 60, 1) into a two-dimensional array (60, 10)
predictions_flat = np.array(predictions).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)
predictions2_flat = np.array(predictions2).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)

# Create a DataFrame
predictions_df = pd.DataFrame(predictions_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])  # Name each column
predictions_df2 = pd.DataFrame(predictions2_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])

# Save predictions_df to CSV file
predictions_df.to_csv('predictions-2-a.csv', index=False)  # index=False Used to not save row indexes
predictions_df2.to_csv('predictions-2-b.csv', index=False)  # index=False Used to not save row indexes

fold_results_df.to_csv('results-2-a.csv', index=False)

# Save the model as a. h5 file
model.save('my_model2.h5')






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
data = pd.read_csv('data-3-A.csv', encoding='ISO-8859-1')
data2 = pd.read_csv('data-3-B.csv', encoding='ISO-8859-1')



# X: First six columns, y: 8th column
X = data.iloc[:, :6].values  # independent variable
y = data.iloc[:, 7].values  # Dependent variable (column 8)

X = scaler.fit_transform(X)


X_test = data2.iloc[:, :6].values  # independent variable
X_test= scaler.fit_transform(X_test)


# Assuming you already have a trained model named model_trained
model_trained = xgb.XGBRegressor()
model_trained.load_model('xgboost_model.json')  # Load the trained XGBoost model

# Custom loss function, combining MSE and MLP gradients with the gradient difference of the training model
def custom_loss(y_true, y_pred, model_trained, X, alpha=0.0001):
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))  # MSE loss

    # Obtain the prediction results of the trained model for X
    trained_preds = model_trained.predict(X)

    # Calculate the gradient of MLP and training model output
    with tf.GradientTape() as tape:
        tape.watch(y_pred)
        model_output = y_pred
    grads_mlp = tape.gradient(model_output, y_pred)

    trained_preds_tensor = tf.convert_to_tensor(trained_preds, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(trained_preds_tensor)
        model_output_trained = trained_preds_tensor
    grads_trained = tape.gradient(model_output_trained, trained_preds_tensor)

    # Calculate the square of the gradient difference as part of the loss
    grad_diff = tf.reduce_mean(tf.square(grads_mlp - grads_trained))

    # Total loss: weighted sum of MSE and gradient difference
    total_loss = mse_loss + alpha * grad_diff
    return total_loss

n_splits=10
# 10-fold cross-validation
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Store the error of each fold
fold_results = []

# Define MLP model
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(5, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(2, activation='relu', input_dim=X.shape[1], kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # # tf.keras.layers.Dense(100, activation='relu'),
        # tf.keras.layers.Dense(80, activation='relu'),
        # # tf.keras.layers.Dense(20, activation='relu'),
        # # tf.keras.layers.Dense(5, activation='relu'),
        # tf.keras.layers.Dense(40, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        # tf.keras.layers.Dropout(0.2),
        # tf.keras.layers.Dense(10, activation='relu', kernel_regularizer=regularizers.l2(0.5)),
        tf.keras.layers.Dense(1)  # Output layer, predicting a continuous value
    ])

    model.compile(optimizer='adam', loss=lambda y_true, y_pred: custom_loss(y_true, y_pred, model_trained, X))
    return model

train_r2 = []
val_r2 = []
train_mse = []
val_mse = []
predictions=[]
predictions2=[]
# Ten fold cross validation
for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Training fold {fold + 1}")

    # Split training and validation sets
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Create a new model
    model = build_model()

    # train the model
    model.fit(X_train, y_train, epochs=20000, batch_size=32,verbose=0)

    # Make predictions on the training and validation sets
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # Calculate R2 and MSE
    train_r2.append(r2_score(y_train, train_pred))
    val_r2.append(r2_score(y_val, val_pred))
    train_mse.append(mean_squared_error(y_train, train_pred))
    val_mse.append(mean_squared_error(y_val, val_pred))

    predictions.append(  model.predict(X))
    predictions2.append(model.predict(X_test))

fold_results.append({
    'Train R2': np.mean(train_r2),
    'Val R2': np.mean(val_r2),
    'Train MSE': np.mean(train_mse),
    'Val MSE': np.mean(val_mse),
    'Train R2 Std': np.std(train_r2),
    'Val R2 Std': np.std(val_r2),
    'Train MSE Std': np.std(train_mse),
    'Val MSE Std': np.std(val_mse),
})

# Display the results of all folds
fold_results_df = pd.DataFrame(fold_results)
print(fold_results_df)
# Save results_df to CSV file
# Predicting the entire dataset

# Flatten the arrays of predictions and predictions 2, and convert the three-dimensional array (10, 60, 1) into a two-dimensional array (60, 10)
predictions_flat = np.array(predictions).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)
predictions2_flat = np.array(predictions2).reshape(-1, n_splits)  # (10, 60, 1) -> (60, 10)

# Create a DataFrame
predictions_df = pd.DataFrame(predictions_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])  # Name each column
predictions_df2 = pd.DataFrame(predictions2_flat, columns=[f'Fold {i+1}' for i in range(n_splits)])

# Save predictions_df to CSV file
predictions_df.to_csv('predictions-3-a.csv', index=False)  # Index=False is used to not save row indexes
predictions_df2.to_csv('predictions-3-b.csv', index=False)  # Index=False is used to not save row indexes

fold_results_df.to_csv('results-3-a.csv', index=False)

# Save the model as a. h5 file
model.save('my_model3.h5')

import glob

# Retrieve all newly added data files
new_data_files = sorted(glob.glob('new-data-*.csv'))

for file in new_data_files:
    print(f"Training on {file}")
    new_data = pd.read_csv(file, encoding='ISO-8859-1')
    
    X_new = new_data.iloc[:, :6].values
    y_new = new_data.iloc[:, 7].values
    X_new = scaler.transform(X_new)

    # continuous training
    model.fit(X_new, y_new, epochs=1000, batch_size=32, verbose=0)

# Save the final model
model.save('my_model1_incremental_final.h5')
