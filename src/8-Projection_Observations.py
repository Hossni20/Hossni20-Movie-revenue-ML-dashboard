import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

current_folder = os.getcwd()
print("Chargement des données pour la projection des observations...")
df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(12, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, c='teal', edgecolors='k', s=40)
plt.axhline(0, color='grey', linestyle='--', linewidth=1.5)
plt.axvline(0, color='grey', linestyle='--', linewidth=1.5)
variance_pc1 = pca.explained_variance_ratio_[0] * 100
variance_pc2 = pca.explained_variance_ratio_[1] * 100
plt.xlabel(f"Composante Principale 1 (PC1) - {variance_pc1:.1f}%", fontsize=12, fontweight='bold')
plt.ylabel(f"Composante Principale 2 (PC2) - {variance_pc2:.1f}%", fontsize=12, fontweight='bold')
plt.title("Projection des Observations (Films) sur le 1er Plan Factoriel", fontsize=16, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
output_image = os.path.join(current_folder, 'projection_observations.png')
plt.savefig(output_image, dpi=300)
plt.show()