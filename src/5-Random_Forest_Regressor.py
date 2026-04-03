import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

current_folder = os.getcwd()
print("Loading clustered data...")
df = pd.read_excel('clustered_movie_data.xlsx') 
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'Cluster_ID']
X = df[features]
y = df['revenue']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training the Random Forest AI... (This might take a few seconds)")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
results = pd.DataFrame({
    'Movie': df.loc[X_test.index, 'original_title'],
    'Actual Revenue': y_test,
    'Predicted Revenue': y_pred
})
results['Actual Revenue'] = results['Actual Revenue'].apply(lambda x: f"${x:,.0f}")
results['Predicted Revenue'] = results['Predicted Revenue'].apply(lambda x: f"${x:,.0f}")
txt_output = os.path.join(current_folder, 'regression_results_report.txt')
with open(txt_output, 'w', encoding='utf-8') as file:
    file.write("MODEL ACCURACY METRICS:\n")
    file.write("-------------------------\n")
    file.write(f"R-squared (Accuracy Score): {r2:.2f}\n") 
    file.write(f"Root Mean Squared Error:   ${rmse:,.2f}\n")
    
    file.write("--- SAMPLE: ACTUAL VS PREDICTED REVENUE ---\n")
    sample_results = results.sample(15, random_state=42)
    file.write(sample_results.to_string(index=False))