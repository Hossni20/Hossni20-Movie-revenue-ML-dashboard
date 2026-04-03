import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.spatial import Voronoi, voronoi_plot_2d
import os

current_folder = os.getcwd()
print("Chargement des données pour le diagramme de Voronoï...")
df = pd.read_excel('clustered_movie_data.xlsx')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X_scaled = StandardScaler().fit_transform(df[features])
X_pca = PCA(n_components=2).fit_transform(X_scaled)
print("Calcul des cellules de Voronoï pour tous les films... (Cela peut prendre un instant)")
vor = Voronoi(X_pca)
fig, ax = plt.subplots(figsize=(14, 10))
voronoi_plot_2d(vor, ax=ax, show_vertices=False, line_colors='gray', line_width=0.5, line_alpha=0.6, point_size=0)
colors = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2']
cluster_names = ['Standard Commercial', 'Small/Indie', 'Mega-Blockbuster', 'Mid-Range']
for i in range(4):
    points = X_pca[df['Cluster_ID'] == i]
    ax.scatter(points[:, 0], points[:, 1], c=colors[i], label=f'Cluster {i}: {cluster_names[i]}', alpha=0.8, edgecolors='w', s=30, zorder=3)

x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
plt.title('Diagramme de Voronoï - Tous les films (Mosaïque d\'influence)', fontsize=18, fontweight='bold')
plt.xlabel('Composante Principale 1 (Budget/Popularité)')
plt.ylabel('Composante Principale 2 (Qualité/Niche)')
plt.legend(loc='best', fontsize=10)
plt.tight_layout()
output_image = os.path.join(current_folder, 'voronoi_all_movies.png')
plt.savefig(output_image, dpi=300)
plt.show()