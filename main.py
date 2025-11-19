import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import plot_partial_dependence
from sklearn.inspection import permutation_importance
import lime
from lime.lime_tabular import LimeTabularExplainer
import shap
from sklearn.feature_selection import RFE
from sklearn.feature_selection import mutual_info_regression
import seaborn as sns
from skopt import gp_minimize  # Bayesian optimization


def mean_absolute_relative_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))

# Read CSV file
df = pd.read_csv('data-3-A.csv', encoding='ISO-8859-1')
df2 = pd.read_csv('data-3-B.csv', encoding='ISO-8859-1')

# Extract the first six columns as independent variables X
X = df.iloc[:, 0:6].values  # Select the first six columns
# Extract the eighth column as the dependent variable y
y = df.iloc[:, 7].values  # The eighth column (since the index starts from 0, it is the seventh column)

x_test=df2.iloc[:, 0:6].values
y_test=df2.iloc[:, 7].values
# scaler = StandardScaler()
# X = scaler.fit_transform(X)
# x_test = scaler.fit_transform(x_test)
# # 1. Define various models
# models = {
#     'CatBoost': CatBoostRegressor(iterations=100, learning_rate=0.1, depth=6, verbose=False),
#     'XGBoost': xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100),
#     'KNN': KNeighborsRegressor(),
#     'RF': RandomForestRegressor(n_estimators=100),
#     'SVM': SVR()
# }
# Define Basic Learner (Decision Tree)
# 1. Define various models and add some parameters to prevent overfitting
models = {

    'CatBoost': CatBoostRegressor(iterations=100, learning_rate=0.1, depth=6, verbose=False),

    'XGBoost': xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,
                                max_depth=6, reg_lambda=0.1, reg_alpha=0.1,
                                ),
    'Lasso':   Lasso(alpha=0.1),
    'DecisionTree':DecisionTreeRegressor(max_depth=15, random_state=42),
    'RF': RandomForestRegressor(n_estimators=20),
    'SVM': SVR(C=10, kernel='rbf', epsilon=0.001),
    'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.1),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
    'KNN': KNeighborsRegressor()
}




# 2. Ten fold cross validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# 3. storage result
results = []
results2 = []
predictions = {model_name: [] for model_name in models.keys()}  # Used to store the training results of each model
predictions2 = {model_name: [] for model_name in models.keys()}  # Used to store the training results of each model

# 4. Perform ten fold cross validation on each model
for model_name, model in models.items():
    train_errors = []
    val_errors = []
    train_r2 = []
    val_r2 = []
    train_mse = []
    val_mse = []
    # Calculate the MAE of the training and validation sets
    train_rmse=[]
    val_rmse=[]
    train_MAE=[]
    val_MAE=[]
    train_MARE = []
    val_MARE = []

    # Record each training error
    for train_index, val_index in kf.split(X):
        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]
        y_train=  y_train.ravel()
        # train the model
        model.fit(X_train, y_train)

        # Calculate training error and validation error
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        # Calculate R2 and MSE
        train_r2.append(r2_score(y_train, train_pred))
        val_r2.append(r2_score(y_val, val_pred))

        train_mse.append(mean_squared_error(y_train, train_pred))
        val_mse.append(mean_squared_error(y_val, val_pred))

        # Calculate RMSE (Root Mean Square Error)
        train_rmse.append( np.sqrt(mean_squared_error(y_train, train_pred)))
        val_rmse.append( np.sqrt(mean_squared_error(y_val, val_pred)))


        # Calculate the MAE of the training and validation sets
        train_MAE.append( mean_absolute_error(y_train, train_pred))
        val_MAE.append(mean_absolute_error(y_val, val_pred))

        # Calculate the MARE of the training and validation sets
        train_MARE.append(mean_absolute_relative_error(y_train, train_pred))
        val_MARE.append(mean_absolute_relative_error(y_val, val_pred))

    # Save the results of each model
    results.append({
        'Model': model_name,
        'Train R2': np.mean(train_r2),
        'Val R2': np.mean(val_r2),
        'Train MSE': np.mean(train_mse),
        'Val MSE': np.mean(val_mse),
        'Train RMSE': np.mean(train_rmse),
        'Val RMSE': np.mean(val_rmse),
        'Train MAE': np.mean(train_MAE),
        'Val MAE': np.mean(val_MAE),
        'Train MARE': np.mean(train_MARE),
        'Val MARE': np.mean(val_MARE),
    })
    results2.append({
        'Model': model_name,
        'Train R2': train_r2,
        'Val R2': val_r2,
        'Train MSE': train_mse,
        'Val MSE': val_mse,
        'Train RMSE': train_rmse,
        'Val RMSE': val_rmse,
        'Train MAE': train_MAE,
        'Val MAE': val_MAE,
        'Train MARE': train_MARE,
        'Val MARE': val_MARE,
    })

    model_predictions = model.predict(X)  # Predict all X data
    predictions[model_name] = model_predictions  # Store predicted values

    model_predictions2 = model.predict(x_test)  # Predict all X data
    predictions2[model_name] = model_predictions2  #Store predicted values

    if model_name=='XGBoost':
        model.save_model('xgboost_model.json')

        # Using SHAP to explain the model
        # explainer = shap.Explainer(model, X_train)  # Initialize SHAP interpreter
        # shap_values = explainer(X_train)  # Calculate the SHAP value for each sample
        # shap_values_array = shap_values.values  # The shape is (number of samples, number of features)
        # feature_contributions = np.mean(np.abs(shap_values_array), axis=0)
        # feature_names = [str(i+1) for i in range(X_train.shape[1])]
        # contribution_df = pd.DataFrame({
        #     'Feature': feature_names,
        #     'Average Contribution (SHAP)': feature_contributions
        # })
        # # visualization
        # plt.barh(contribution_df['Feature'], contribution_df['Average Contribution (SHAP)'])
        # plt.xlabel('Average SHAP Contribution')
        # plt.title('Feature Contribution to Prediction (Based on SHAP)')
        # plt.show()

        # permutation The Importance of Computational Features
        # result = permutation_importance(model, X_train, y_train, n_repeats=10, random_state=42)
        # # The importance of visual features
        # feature_names = [str(i + 1) for i in range(X_train.shape[1])]
        # plt.barh(feature_names, result.importances_mean)
        # plt.xlabel('Permutation Importance')
        # plt.ylabel('Features')
        # plt.title('Permutation Feature Importance')
        # plt.show()


        # Use RFE for feature selection, select the 5 most important features
        feature_names = [str(i + 1) for i in range(X_train.shape[1])]
        selector = RFE(model, n_features_to_select=1)  # Select 5 features
        selector = selector.fit(X_train, y_train)

        # Print whether each feature is selected (True is selected)
        print("Features selected by RFE:")
        print(pd.DataFrame({
            'Feature': feature_names,
            'Selected': selector.support_,
            'Ranking': selector.ranking_
        }))
        sorted_ranking = selector.ranking_.shape[0]+1-selector.ranking_  # Sort and reverse ranking
        # Visualize the ranking of each feature
        plt.figure(figsize=(10, 6))
        plt.barh(feature_names, sorted_ranking)
        plt.xlabel('Ranking')
        plt.ylabel('Feature')
        plt.title('Feature Ranking (based on RFE)')
        plt.show()

        # Output selected features
        selected_features = feature_names[selector.support_]
        print(f"Selected Features: {selected_features}")

        # Mutual information bivariate
        # # 1. Remove features with a standard deviation of 0 (i.e. constant features)
        # std_devs = X.std(axis=0)
        # X_train_non_constant = X[:, std_devs > 0]  # Only retain features with standard deviation greater than 0
        #
        # # 2. Data standardization: Ensuring that features are at the same scale helps calculate mutual information
        # scaler = StandardScaler()
        # X_train_non_constant_scaled = scaler.fit_transform(X_train_non_constant)
        #
        # # 3. Calculate the mutual information between each pair of independent variables and the dependent variable
        # mutual_info = mutual_info_regression(X_train_non_constant_scaled, y,random_state=5)
        #
        # # Convert mutual information into Series for easy viewing
        # mutual_info_series = pd.Series(mutual_info,
        #                                index=[f"Feature {i + 1}" for i in range(X_train_non_constant_scaled.shape[1])],
        #                                name='Mutual Information with Target')
        #
        # # Print the mutual information value between each independent variable and the dependent variable
        # print("Mutual Information with Target (y):")
        # print(mutual_info_series)
        #
        # # 4. Calculate the mutual information matrix (symmetry matrix) between independent variables
        # mi_matrix = np.zeros((X_train_non_constant_scaled.shape[1], X_train_non_constant_scaled.shape[1]))
        #
        # # Calculate the mutual information between all feature pairs
        # for i in range(X_train_non_constant_scaled.shape[1]):
        #     for j in range(i + 1, X_train_non_constant_scaled.shape[1]):  # Only calculate the upper triangle (to avoid duplicate calculations)
        #         mi_value = \
        #         mutual_info_regression(X_train_non_constant_scaled[:, [i]], X_train_non_constant_scaled[:, [j]],random_state=4)[0]
        #         mi_matrix[i, j] = mi_value
        #         mi_matrix[j, i] = mi_value  # Symmetric filling
        #
        # # Convert the mutual information matrix into a DataFrame for visualization purposes
        # mi_df = pd.DataFrame(mi_matrix,
        #                      columns=[f"Feature {i + 1}" for i in range(X_train_non_constant_scaled.shape[1])],
        #                      index=[f"Feature {i + 1}" for i in range(X_train_non_constant_scaled.shape[1])])
        #
        # # 5. Visualization: Thermal map of contribution between independent variables
        # plt.figure(figsize=(12, 8))
        # sns.heatmap(mi_df, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
        # plt.title('Feature Contribution to Target (Mutual Information)')
        # plt.show()

        # #Bayesian optimization
        # # 1. Define objective function: Maximize the output of the model
        # def objective_function(X):
        #     """
        #     Objective function: Input X (6 eigenvalues) and return the predicted value of the model (negative predicted value, because Bayesian optimization minimizes the objective function)
        #     """
        #     X = np.array(X).reshape(1, -1)  # Ensure that the input is two-dimensional (1,6)
        #     prediction = model.predict(X)  # Obtain the predicted values of the model
        #
        #     # Return a negative predicted value, as Bayesian optimization aims to minimize the objective function and maximize the predicted value
        #     return -prediction[0]   # Taking negative numbers is to maximize the predicted value
        #
        #
        # # 3. Provide a starting point
        # # Assuming we start from a reasonable starting point, such as selecting the mean of the data as the starting point
        # initial_point = [22,30,0.1,4,1300,3]  # Take the mean of training data X_train as the starting point
        #
        # # 2. Set the search space for Bayesian optimization within the range of the minimum and maximum values of each feature in X_train
        # # Assuming that X_train is a 2D array, X_train [:, i] represents the range of the i-th feature
        # # search_space = [(X_train[:, i].min(), X_train[:, i].max()) for i in range(X_train.shape[1])]
        # search_space = [
        #     (14.0, 30.0),  # Feature 1 Scope
        #     (0.0, 99.0),  # Feature 2 Scope
        #     (0.01, 0.25),  # Feature 3 Scope
        #     (3.0, 8.5),  #Feature 4 Scope
        #     (1100.0, 1600.0),  # Feature 5 Scope
        #     (0.0, 10.0)  # Feature 6 Scope
        # ]
        # # 3. Using Bayesian optimization for search
        # result = gp_minimize(objective_function,  # objective function
        #                      search_space,  # search space 
        #                      n_calls=200,  # evaluation count
        #                      verbose=3,  # Record the output of more optimization processes
        #                      x0 = [initial_point],  # starting point
        #                      )  # random seed
        #
        # # 4. Output optimized results
        # best_input = result.x  # Optimal input features
        # best_prediction = -result.fun  # The maximum predicted value (take a negative number to restore the maximum value)
        #
        # print(f"Best input features: {best_input}")
        # print(f"Best prediction: {best_prediction}")
















results_df = pd.DataFrame(results)
results_df2 = pd.DataFrame(results2)
print(results_df)

# After training, use the trained model for prediction
predictions_df = pd.DataFrame(predictions)
predictions_df2 = pd.DataFrame(predictions2)

# Save predictions_df to CSV file
predictions_df.to_csv('predictions-3-a.csv', index=False)  # index=False Used to not save row indexes
predictions_df2.to_csv('predictions-3-b.csv', index=False)  # index=False Used to not save row indexes

# Save results_df to CSV file
# results_df.to_csv('results-1-a.csv', index=False)
results_df2.to_csv('results-3-b.csv', index=False)