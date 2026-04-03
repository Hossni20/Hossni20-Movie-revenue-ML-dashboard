import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import os

current_folder = os.getcwd()
print("Chargement des données pour l'analyse des influences...")
df = pd.read_excel('clustered_movie_data.xlsx') 
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'Cluster_ID']
X = df[features]
y = df['revenue']
print("Calcul de l'influence de chaque variable...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X, y)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Variable': features,
    'Influence (%)': importances * 100
}).sort_values(by='Influence (%)', ascending=True)
plt.figure(figsize=(10, 6))
bars = plt.barh(feature_importance_df['Variable'], feature_importance_df['Influence (%)'], 
                color='mediumseagreen', edgecolor='black', alpha=0.8)

for bar in bars:
    largeur = bar.get_width()
    plt.text(largeur + 0.5, bar.get_y() + bar.get_height()/2, 
            f'{largeur:.1f}%', va='center', fontweight='bold')

plt.title("Qu'est-ce qui influence le plus le revenu d'un film ?", fontsize=16, fontweight='bold')
plt.xlabel("Niveau d'influence (en %)", fontsize=12)
plt.ylabel("Caractéristiques du film", fontsize=12)
plt.xlim(0, max(feature_importance_df['Influence (%)']) + 10)
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()
output_image = os.path.join(current_folder, 'influences_variables.png')
plt.savefig(output_image, dpi=300)
plt.show()