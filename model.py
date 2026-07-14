import pandas as pd   
from sklearn.model_selection import train_test_split  
from sklearn.linear_model import(LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor) 
from sklearn.ensemble import RandomForestRegressor  
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline #data leakages
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
import lightgbm as lgb        
import xgboost as xgb   
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# Load data
data = pd.read_csv(r"USA_Housing.csv")

# Preprocessing
x = data.drop(['Price', 'Address'], axis=1)
y = data['Price']

# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

# Define models
models = {
    'LinearRegression': LinearRegression(),
    'RobustRegression': HuberRegressor(),
    'RidgeRegression': Ridge(),
    'LassoRegression': Lasso(),
    'ElasticNet': ElasticNet(),
    'PolynomialRegression': Pipeline([('poly', PolynomialFeatures(degree=4)), ('linear', LinearRegression())]),
    'SGDRegressor': SGDRegressor(),
    'ANN': MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000),
    'RandomForestRegressor': RandomForestRegressor(),
    'SVM': SVR(),
    'LGBM': lgb.LGBMRegressor(),
    'XGBoost': xgb.XGBRegressor(),
    'KNN': KNeighborsRegressor(),
}

# Train and evaluate models
results = []
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'MSE': mse,
        'MAE': mae,
        'R2': r2
    })
    with open(f"{name}.pkl", 'wb') as f:
        pickle.dump(model, f)


    
results_df = pd.DataFrame(results)

# Sort by R2 score
results_df = results_df.sort_values(by='R2', ascending=False)

# Save to CSV
results_df.to_csv("model_results.csv", index=False)

# Print results
print(results_df)