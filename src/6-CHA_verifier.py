import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

print("Loading all data...")
df = pd.read_excel('clustered_movie_data.xlsx')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X_scaled = StandardScaler().fit_transform(df[features])
linked = linkage(X_scaled, method='ward')
plt.figure(figsize=(14, 7))
dendrogram(linked, 
        orientation='top', 
        distance_sort='descending',
        no_labels=True,
        color_threshold=60)
plt.title('Dendrogram (CHA) - Complete Dataset', fontsize=16, fontweight='bold')
plt.ylabel('Distance (Ward)', fontsize=12)
plt.xlabel('Individual Movies (Unlabeled due to volume)', fontsize=12)
plt.tight_layout()
plt.show()
X_full = df[features + ['Cluster_ID']]
y_full = df['revenue']
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_full, y_full)
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
sorted_features = [X_full.columns[i] for i in indices]
sorted_importances = importances[indices]
plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), sorted_importances, align='center', color='teal', edgecolor='black')
plt.xticks(range(len(importances)), sorted_features, rotation=45, fontsize=11)
plt.title('Feature Importance: What drives Box Office Revenue?', fontsize=14, fontweight='bold')
plt.ylabel('Importance Score', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()