import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os

current_folder = os.getcwd()
print("Chargement des données pour le diagramme de Voronoï...")
df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
X_scaled = StandardScaler().fit_transform(X)
X_pca = PCA(n_components=2).fit_transform(X_scaled)
kmeans_2d = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42)
kmeans_2d.fit(X_pca)
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                    np.arange(y_min, y_max, 0.05))
Z = kmeans_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
plt.figure(figsize=(12, 8))
plt.imshow(Z, interpolation='nearest',
        extent=(xx.min(), xx.max(), yy.min(), yy.max()),
        cmap='Pastel1', aspect='auto', origin='lower', alpha=0.6)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_2d.labels_, 
        cmap='Set1', edgecolor='k', s=35, alpha=0.8)
centroids = kmeans_2d.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=250, 
            linewidths=3, color='red', zorder=10, label='Centroïdes (Centres de Voronoï)')
plt.title('Diagramme de Voronoï : Frontières de décision des Clusters', fontsize=16, fontweight='bold')
plt.xlabel('Composante Principale 1 (PC1)')
plt.ylabel('Composante Principale 2 (PC2)')
plt.legend()
plt.grid(False)
plt.tight_layout()
output_image = os.path.join(current_folder, 'voronoi_kmeans.png')
plt.savefig(output_image, dpi=300)
plt.show()