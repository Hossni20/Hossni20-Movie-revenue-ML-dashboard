import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

current_folder = os.getcwd()
print("Chargement des données pour le Biplot (Graphique Symétrique)...")
df = pd.read_excel('clustered_movie_data.xlsx')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
fig, ax = plt.subplots(figsize=(14, 10))
colors = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2']
for i in range(4):
    points = X_pca[df['Cluster_ID'] == i]
    ax.scatter(points[:, 0], points[:, 1], c=colors[i], alpha=0.4, s=20, label=f'Cluster {i}')

scale_factor = np.max(np.abs(X_pca)) / np.max(np.abs(loadings)) * 0.7 
for i, feature in enumerate(features):
    # Dessiner la flèche
    ax.arrow(0, 0, loadings[i, 0] * scale_factor, loadings[i, 1] * scale_factor, 
            color='darkred', alpha=0.9, width=0.03, head_width=0.15, zorder=4)

    ax.text(loadings[i, 0] * scale_factor * 1.1, loadings[i, 1] * scale_factor * 1.1, 
            feature.upper(), color='black', ha='center', va='center', 
            fontsize=13, fontweight='bold', zorder=5, 
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

ax.axhline(0, color='grey', linestyle='--', linewidth=1.5)
ax.axvline(0, color='grey', linestyle='--', linewidth=1.5)
plt.title('Biplot Symétrique : Films et Variables (ACP)', fontsize=18, fontweight='bold')
plt.xlabel(f"Composante Principale 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=12)
plt.ylabel(f"Composante Principale 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
output_image = os.path.join(current_folder, 'biplot_symetrique.png')
plt.savefig(output_image, dpi=300)
plt.show()