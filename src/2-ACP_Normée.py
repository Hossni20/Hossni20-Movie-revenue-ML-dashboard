import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

print("Loading data for ACP...")
df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data successfully standardized!")
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_ * 100
plt.figure(figsize=(10, 6))
plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7, color='royalblue', align='center', label='Variance Individuelle')
plt.plot(range(1, len(explained_variance) + 1), np.cumsum(explained_variance), marker='o', color='red', linewidth=2, label='Variance Cumulée')
plt.title("Scree Plot (Éboulis des valeurs propres) - ACP", fontsize=14, fontweight='bold')
plt.xlabel("Composantes Principales (PC)", fontsize=12)
plt.ylabel("Pourcentage de variance expliquée (%)", fontsize=12)
plt.xticks(range(1, len(explained_variance) + 1))
plt.legend(loc='best')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
print("Generating Scree Plot...")
plt.show()