# Movie Box Office Prediction & Clustering Analysis

Welcome to the Movie Revenue Predictor project! This repository contains an end-to-end data science pipeline that analyzes a dataset of over 3,000 movies to discover what truly drives box office success.

## Project Overview
Instead of just looking at raw numbers, this project uses advanced machine learning techniques to group similar movies, visualize complex relationships, and predict global revenue. 

**Key Features:**
* **Data Engineering:** Automated downloading and cleaning of the TMDB 5000 Movies dataset via Kaggle.
* **Dimensionality Reduction (PCA):** Compressing features (Budget, Popularity, Runtime, Votes) to visualize the data in 2D and 3D space.
* **Unsupervised Learning:** Using **K-Means Clustering** (optimized via the Elbow Method) and **Hierarchical Clustering (Ward)** to segment movies into distinct categories.
* **Advanced Visualizations:** Utilizing Symmetric Biplots and **Voronoi Diagrams** to define clear mathematical boundaries between movie clusters.
* **Predictive Modeling:** Training a **Random Forest Regressor** to predict a movie's worldwide revenue and extract the most influential features.
* **Interactive Dashboard:** A fully functional **Streamlit** web app to explore the data and models dynamically.

---

## How to Run Locally

Follow these steps to run the Jupyter Notebook and the interactive dashboard on your own machine:

### Step 1: Clone the repository
### Step 2: Install dependencies
Ensure you have Python installed, then install the required libraries using the `requirements.txt` file:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

### Step 3: Explore the Jupyter Notebook
To see the full story of the data, the mathematical modeling, and the generated charts, launch Jupyter Lab:
\`\`\`bash
jupyter-lab Movie_Revenue_Analysis.ipynb
\`\`\`

### Step 4: Launch the Interactive Dashboard
To interact with the final model and visualize the data dynamically, run the Streamlit application:
\`\`\`bash
streamlit run app.py
\`\`\`

---
*Built with Python, Scikit-Learn, Pandas, and Streamlit.*