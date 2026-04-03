import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

current_folder = os.getcwd()
df = pd.read_excel('cleaned_movie_data.xlsx', sheet_name='Data')
features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
X_scaled = StandardScaler().fit_transform(df[features])
X_pca = PCA(n_components=3).fit_transform(X_scaled)
print("Running K-Means algorithm with 4 clusters...")
kmeans = KMeans(n_clusters=4, init='k-means++', max_iter=300, n_init=10, random_state=42)
df['Cluster_ID'] = kmeans.fit_predict(X_pca)
excel_output = os.path.join(current_folder, 'clustered_movie_data.xlsx')
df.to_excel(excel_output, index=False)
txt_output = os.path.join(current_folder, 'cluster_summary_report.txt')
with open(txt_output, 'w', encoding='utf-8') as file:
    file.write("Total Movies per Cluster:\n")
    file.write("-------------------------\n")
    counts = df['Cluster_ID'].value_counts().sort_index()
    for cluster_num, count in counts.items():
        file.write(f"Cluster {cluster_num}: {count} movies\n")
    
    for i in range(4):
        file.write(f"\n--- SAMPLE OF MOVIES IN CLUSTER {i} ---\n")
        sample = df[df['Cluster_ID'] == i][['original_title', 'budget', 'revenue']].head(10)
        
        file.write(sample.to_string(index=False))