import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

current_folder = os.getcwd()
print("Loading data for Correlation Circle...")
df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA()
pca.fit(X_scaled)
correlations = pca.components_.T * np.sqrt(pca.explained_variance_)
fig, ax = plt.subplots(figsize=(8, 8))
circle = plt.Circle((0, 0), 1, color='royalblue', fill=False, linestyle='--', linewidth=1.5)
ax.add_patch(circle)
for i, feature in enumerate(features):
    plt.arrow(0, 0, correlations[i, 0], correlations[i, 1], 
            color='darkred', alpha=0.8, head_width=0.04, head_length=0.04, linewidth=1.5)

    plt.text(correlations[i, 0] * 1.15, correlations[i, 1] * 1.15, 
            feature, color='black', ha='center', va='center', fontsize=11, fontweight='bold')

plt.axhline(0, color='grey', linestyle='--', linewidth=1)
plt.axvline(0, color='grey', linestyle='--', linewidth=1)

plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.xlabel(f"Composante Principale 1 (PC1) - {pca.explained_variance_ratio_[0]*100:.1f}%", fontsize=12, fontweight='bold')
plt.ylabel(f"Composante Principale 2 (PC2) - {pca.explained_variance_ratio_[1]*100:.1f}%", fontsize=12, fontweight='bold')
plt.title("Cercle des Corrélations (ACP)", fontsize=16, fontweight='bold')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()

output_image = os.path.join(current_folder, 'cercle_correlations.png')
plt.savefig(output_image, dpi=300)
plt.show()