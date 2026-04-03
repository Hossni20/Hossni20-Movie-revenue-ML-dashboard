import pandas as pd
import matplotlib.pyplot as plt
import os

current_folder = os.getcwd()
print("Chargement des données clusterisées...")
df = pd.read_excel('clustered_movie_data.xlsx') 
plt.figure(figsize=(8, 6))
cluster_counts = df['Cluster_ID'].value_counts().sort_index()
colors = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2'] 
bars = plt.bar(cluster_counts.index, cluster_counts.values, color=colors, edgecolor='black', alpha=0.8)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 10, int(yval), ha='center', va='bottom', fontweight='bold')

plt.title("Répartition du nombre de films par Cluster", fontsize=15, fontweight='bold')
plt.xlabel("Numéro du Cluster", fontsize=12)
plt.ylabel("Nombre de films", fontsize=12)
plt.xticks(cluster_counts.index)
plt.grid(axis='y', linestyle='--', alpha=0.7)
output_img1 = os.path.join(current_folder, 'repartition_films_cluster.png')
plt.savefig(output_img1, dpi=300)
plt.show()
plt.figure(figsize=(10, 6))
df.boxplot(column='revenue', by='Cluster_ID', grid=False, 
        patch_artist=True, boxprops=dict(facecolor='lightblue', color='black'),
        medianprops=dict(color='red', linewidth=2), figsize=(10, 6))
plt.title("Répartition des Revenus (Boxplot) selon le Cluster", fontsize=15, fontweight='bold')
plt.suptitle("")
plt.xlabel("Numéro du Cluster", fontsize=12)
plt.ylabel("Revenu Mondial (en milliards de $)", fontsize=12)
output_img2 = os.path.join(current_folder, 'repartition_revenus_boxplot.png')
plt.savefig(output_img2, dpi=300)
plt.show()
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'revenue']
fig, axes = plt.subplots(figsize=(14, 10))
df[features].hist(ax=axes, bins=30, color='teal', edgecolor='black', alpha=0.7)
plt.suptitle("Distribution Globale des Variables du Dataset", fontsize=18, fontweight='bold')
plt.tight_layout()
output_img3 = os.path.join(current_folder, 'distribution_variables.png')
plt.savefig(output_img3, dpi=300)
plt.show()