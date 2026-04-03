import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.spatial import Voronoi, voronoi_plot_2d, ConvexHull
from scipy.cluster.hierarchy import dendrogram, linkage
import os

st.set_page_config(page_title="Movie Revenue Predictor & Analytics", layout="wide")
@st.cache_resource
def load_and_train():
    data_path = "data/clustered_movie_data.xlsx"
    df = pd.read_excel(data_path)
    features = ['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca_full = PCA().fit(X_scaled)
    pca_3d = PCA(n_components=3)
    X_pca_3d = pca_3d.fit_transform(X_scaled)
    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42).fit(X_pca_3d)
    kmeans_2d = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42).fit(X_pca_2d)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    X_rf = df[features + ['Cluster_ID']]
    y_rf = df['revenue']
    X_train, X_test, y_train, y_test = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    ai_precision = r2_score(y_test, y_pred) * 100
    return df, scaler, pca_full, pca_3d, pca_2d, X_scaled, X_pca_3d, X_pca_2d, kmeans, kmeans_2d, rf_model, features, ai_precision, y_test, y_pred

df, scaler, pca_full, pca_3d, pca_2d, X_scaled, X_pca_3d, X_pca_2d, kmeans, kmeans_2d, rf_model, features, ai_precision, y_test, y_pred = load_and_train()

st.title("🎬 Complete Movie Machine Learning Dashboard")
st.markdown("Predict a movie's success and explore all the mathematical visualizations.")
tab1, tab2 = st.tabs(["🔮 Revenue Predictor", "📊 Full Analytics & Graphs"])
with tab1:
    st.sidebar.header("Movie Specifications")
    st.sidebar.metric(label="🧠 AI Model Precision (R²)", value=f"{ai_precision:.1f}%")
    st.sidebar.markdown("---")
    input_budget = st.sidebar.number_input("Budget ($)", min_value=0, value=50000000, step=1000000)
    input_popularity = st.sidebar.slider("Popularity Score", 0.0, 300.0, 30.0)
    input_runtime = st.sidebar.slider("Runtime (Minutes)", 1, 240, 100)
    input_vote_avg = st.sidebar.slider("Expected Vote Average (0-10)", 0.0, 10.0, 6.5)
    input_vote_count = st.sidebar.number_input("Expected Number of Votes", min_value=0, value=1000)
    if st.sidebar.button("Predict Revenue", type="primary"):
        user_data = np.array([[input_budget, input_popularity, input_runtime, input_vote_avg, input_vote_count]])
        user_scaled = scaler.transform(user_data)
        user_pca = pca_3d.transform(user_scaled)
        user_cluster = kmeans.predict(user_pca)[0]
        
        final_input = np.column_stack((user_data, [user_cluster]))
        prediction = rf_model.predict(final_input)[0]
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Prediction Result")
            st.metric(label="Estimated Box Office Revenue", value=f"${prediction:,.2f}")
            cluster_names = {0: "Standard Commercial", 1: "Small/Indie", 2: "Mega-Blockbuster", 3: "Mid-Range"}
            st.info(f"**AI Classification:** Cluster {user_cluster} ({cluster_names.get(user_cluster, 'Unknown')})")

        with col2:
            st.subheader("Model Insights")
            st.write(f"- **Standardized Score (PC1):** {user_pca[0][0]:.2f}")
            progress_val = min(max(input_popularity / 300, 0.0), 1.0)
            st.progress(progress_val, text="Market Hype Level")
    else:
        st.write("Enter movie specs in the sidebar and click **Predict Revenue**!")

with tab2:
    st.subheader("Interactive Graph Generation")
    graph_choice = st.selectbox(
        "Choose a visualization to run:",
        [
            "1. PCA Scree Plot (Data Compression)",
            "2. Elbow Method (Optimal Clusters)",
            "3. Correlation Circle",
            "4. 2D Projection of Observations",
            "5. Cluster Distributions (Boxplot)",
            "6. Feature Importances (Random Forest)",
            "7. K-Means Clusters with Convex Hulls",
            "8. Voronoi Diagram (K-Means Centroids)",
            "9. Voronoi Diagram (All Points)",
            "10. Symmetric Biplot",
            "11. Massive Dendrogram (Hierarchical Clustering)",
            "12. AI Precision Proof (Actual vs Predicted)"
        ]
    )
    
    colors = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2']
    cluster_names_list = ['Standard Commercial', 'Small/Indie', 'Mega-Blockbuster', 'Mid-Range']

    if st.button("Generate Selected Graph"):
        with st.spinner('Calculating and drawing graph...'):
            fig, ax = plt.subplots(figsize=(12, 8))
            
            if "Scree Plot" in graph_choice:
                explained_variance = pca_full.explained_variance_ratio_ * 100
                ax.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7, color='royalblue', label='Variance Individuelle')
                ax.plot(range(1, len(explained_variance) + 1), np.cumsum(explained_variance), marker='o', color='red', linewidth=2, label='Variance Cumulée')
                ax.set_title("Scree Plot - ACP Variance", fontsize=16, fontweight='bold')
                ax.set_xlabel("Composantes Principales")
                ax.set_ylabel("Pourcentage de Variance Expliquée (%)")
                ax.legend()
                st.pyplot(fig)

            elif "Elbow Method" in graph_choice:
                wcss = []
                for i in range(1, 11):
                    km = KMeans(n_clusters=i, init='k-means++', n_init=10, random_state=42)
                    km.fit(X_pca_3d)
                    wcss.append(km.inertia_)
                ax.plot(range(1, 11), wcss, marker='o', linestyle='--', color='teal', linewidth=2, markersize=8)
                ax.set_title('Méthode du Coude (Elbow Method)', fontsize=16, fontweight='bold')
                ax.set_xlabel('Nombre de Clusters (K)')
                ax.set_ylabel('Inertie (WCSS)')
                st.pyplot(fig)

            elif "Correlation Circle" in graph_choice:
                correlations = pca_2d.components_.T * np.sqrt(pca_2d.explained_variance_)
                circle = plt.Circle((0, 0), 1, color='royalblue', fill=False, linestyle='--', linewidth=1.5)
                ax.add_patch(circle)
                for i, feature in enumerate(features):
                    ax.arrow(0, 0, correlations[i, 0], correlations[i, 1], color='darkred', alpha=0.8, head_width=0.04)
                    ax.text(correlations[i, 0] * 1.15, correlations[i, 1] * 1.15, feature, color='black', ha='center', fontweight='bold')
                ax.axhline(0, color='grey', linestyle='--')
                ax.axvline(0, color='grey', linestyle='--')
                ax.set_xlim(-1.2, 1.2)
                ax.set_ylim(-1.2, 1.2)
                ax.set_title("Cercle des Corrélations (PCA)", fontsize=16, fontweight='bold')
                st.pyplot(fig)

            elif "2D Projection" in graph_choice:
                ax.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], alpha=0.5, c='teal', edgecolors='k', s=40)
                ax.axhline(0, color='grey', linestyle='--')
                ax.axvline(0, color='grey', linestyle='--')
                ax.set_title("Projection des Observations en 2D", fontsize=16, fontweight='bold')
                st.pyplot(fig)

            elif "Cluster Distributions" in graph_choice:
                fig.clf() 
                df.boxplot(column='revenue', by='Cluster_ID', grid=False, 
                        patch_artist=True, boxprops=dict(facecolor='lightblue'),
                        figsize=(12, 8))
                plt.title("Répartition des Revenus par Cluster", fontsize=16, fontweight='bold')
                plt.suptitle("") 
                st.pyplot(plt.gcf())

            elif "Feature Importances" in graph_choice:
                importances = rf_model.feature_importances_
                feats = features + ['Cluster_ID']
                sorted_idx = np.argsort(importances)
                ax.barh([feats[i] for i in sorted_idx], importances[sorted_idx] * 100, color='mediumseagreen', edgecolor='black')
                ax.set_title("Influence des Variables sur le Revenu", fontsize=16, fontweight='bold')
                ax.set_xlabel("Influence (%)")
                st.pyplot(fig)

            elif "Convex Hulls" in graph_choice:
                for i in range(4):
                    points = X_pca_2d[df['Cluster_ID'] == i]
                    ax.scatter(points[:, 0], points[:, 1], c=colors[i], label=cluster_names_list[i], alpha=0.5, edgecolors='k')
                    if len(points) >= 3:
                        hull = ConvexHull(points)
                        hull_indices = np.append(hull.vertices, hull.vertices[0])
                        ax.plot(points[hull_indices, 0], points[hull_indices, 1], c=colors[i], lw=2)
                        ax.fill(points[hull.vertices, 0], points[hull.vertices, 1], alpha=0.1, c=colors[i])
                ax.set_title('Clusters K-Means avec Enveloppes Convexes', fontsize=16, fontweight='bold')
                ax.legend()
                st.pyplot(fig)

            elif "Voronoi Diagram (K-Means" in graph_choice:
                x_min, x_max = X_pca_2d[:, 0].min() - 1, X_pca_2d[:, 0].max() + 1
                y_min, y_max = X_pca_2d[:, 1].min() - 1, X_pca_2d[:, 1].max() + 1
                xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))
                Z = kmeans_2d.predict(np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)
                ax.imshow(Z, interpolation='nearest', extent=(xx.min(), xx.max(), yy.min(), yy.max()), cmap='Pastel1', aspect='auto', origin='lower', alpha=0.6)
                ax.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=kmeans_2d.labels_, cmap='Set1', edgecolor='k', s=35, alpha=0.8)
                centroids = kmeans_2d.cluster_centers_
                ax.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=250, linewidths=3, color='red', label='Centroïdes')
                ax.set_title('Frontières de décision de Voronoï (K-Means)', fontsize=16, fontweight='bold')
                st.pyplot(fig)

            elif "Voronoi Diagram (All" in graph_choice:
                vor = Voronoi(X_pca_2d)
                fig.clf()
                fig = voronoi_plot_2d(vor, show_vertices=False, line_colors='gray', line_width=0.5, point_size=0)
                ax = fig.gca()
                for i in range(4):
                    points = X_pca_2d[df['Cluster_ID'] == i]
                    ax.scatter(points[:, 0], points[:, 1], c=colors[i], alpha=0.8, edgecolors='w', s=30)
                ax.set_xlim(X_pca_2d[:, 0].min() - 1, X_pca_2d[:, 0].max() + 1)
                ax.set_ylim(X_pca_2d[:, 1].min() - 1, X_pca_2d[:, 1].max() + 1)
                ax.set_title('Diagramme de Voronoï Complet', fontsize=16, fontweight='bold')
                fig.set_size_inches(12, 8)
                st.pyplot(fig)

            elif "Biplot" in graph_choice:
                loadings = pca_2d.components_.T * np.sqrt(pca_2d.explained_variance_)
                for i in range(4):
                    points = X_pca_2d[df['Cluster_ID'] == i]
                    ax.scatter(points[:, 0], points[:, 1], c=colors[i], alpha=0.3, s=20)
                scale_factor = np.max(np.abs(X_pca_2d)) / np.max(np.abs(loadings)) * 0.7 
                for i, feature in enumerate(features):
                    ax.arrow(0, 0, loadings[i, 0] * scale_factor, loadings[i, 1] * scale_factor, color='darkred', width=0.03, head_width=0.15)
                    ax.text(loadings[i, 0] * scale_factor * 1.1, loadings[i, 1] * scale_factor * 1.1, feature.upper(), color='black', fontweight='bold', bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                ax.axhline(0, color='grey', linestyle='--')
                ax.axvline(0, color='grey', linestyle='--')
                ax.set_title('Biplot Symétrique', fontsize=16, fontweight='bold')
                st.pyplot(fig)

            elif "Dendrogram" in graph_choice:
                st.info("Computing Hierarchical Clustering for 3,000+ points... this might take a couple of seconds.")
                linked = linkage(X_scaled, method='ward')
                dendrogram(linked, orientation='top', distance_sort='descending', no_labels=True, color_threshold=60, ax=ax)
                ax.set_title('Dendrogramme (Clustering Hiérarchique)', fontsize=16, fontweight='bold')
                ax.set_ylabel('Distance (Ward)')
                st.pyplot(fig)
            
            elif "Precision Proof" in graph_choice:
                ax.scatter(y_test, y_pred, alpha=0.6, color='teal', edgecolor='white', s=50)
                
                max_val = max(y_test.max(), y_pred.max())
                ax.plot([0, max_val], [0, max_val], color='red', linestyle='--', linewidth=2, label='100% Perfect Precision Line')
                
                ax.set_title(f'Preuve de l\'IA : Revenus Réels vs Prédits (Précision = {ai_precision:.1f}%)', fontsize=16, fontweight='bold')
                ax.set_xlabel('Revenus Réels ($)', fontsize=12)
                ax.set_ylabel('Revenus Prédits par l\'IA ($)', fontsize=12)
                ax.legend()
                
                ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
                ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${int(x):,}"))
                
                st.pyplot(fig)