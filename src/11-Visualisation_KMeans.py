import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull
import os

current_folder = os.getcwd()
df = pd.read_excel('clustered_movie_data.xlsx')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X_scaled = StandardScaler().fit_transform(df[features])
X_pca = PCA(n_components=2).fit_transform(X_scaled)
plt.figure(figsize=(12, 8))
colors = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2']
cluster_names = ['Standard Commercial', 'Small/Indie', 'Mega-Blockbuster', 'Mid-Range']
for i in range(4):
    points = X_pca[df['Cluster_ID'] == i]
    plt.scatter(points[:, 0], points[:, 1], c=colors[i], label=f'Cluster {i}: {cluster_names[i]}', alpha=0.5, edgecolors='k')
    if len(points) >= 3:
        hull = ConvexHull(points)
        hull_indices = np.append(hull.vertices, hull.vertices[0])
        plt.plot(points[hull_indices, 0], points[hull_indices, 1], c=colors[i], lw=2)
        plt.fill(points[hull.vertices, 0], points[hull.vertices, 1], alpha=0.1, c=colors[i])

plt.title('Movie Clusters with Highlighted Boundaries', fontsize=16, fontweight='bold')
plt.xlabel('Composante Principale 1 (Budget/Popularity)')
plt.ylabel('Composante Principale 2 (Quality/Niche)')
plt.legend(loc='best')
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
output_image = os.path.join(current_folder, 'kmeans_circled_clusters.png')
plt.savefig(output_image, dpi=300)
plt.show()