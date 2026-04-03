import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
print("Data compressed into 3 Principal Components.")
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_pca)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='purple', linewidth=2, markersize=8)
plt.title('The Elbow Method (Méthode du Coude)', fontsize=14, fontweight='bold')
plt.xlabel('Nombre de Clusters (K)', fontsize=12)
plt.ylabel('WCSS (Inertie Intra-Classe)', fontsize=12)
plt.xticks(range(1, 11))
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
print("Generating the Elbow graph...")
plt.show()