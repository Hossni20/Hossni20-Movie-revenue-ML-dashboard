import kagglehub
import pandas as pd
import os

#Setup paths
current_folder = os.getcwd()
print("Downloading dataset from Kaggle...")
kaggle_cache_path = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")
cached_raw_file = os.path.join(kaggle_cache_path, "tmdb_5000_movies.csv")

#Load and Clean the Data
df = pd.read_csv(cached_raw_file)
columns_to_keep = ['original_title', 'budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'revenue']
df_clean = df[columns_to_keep].dropna()
df_clean = df_clean[(df_clean['budget'] > 0) & (df_clean['revenue'] > 0)]

legend_data = {
    'Column Name': ['original_title', 'budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'revenue'],
    'Description': [
        'The original title of the movie',
        'The production budget of the movie in USD',
        'A numeric score calculating the social/web popularity of the movie',
        'The duration of the movie in minutes',
        'The average rating out of 10 based on viewer votes',
        'The total number of viewer votes received',
        'The total worldwide box office revenue in USD (Our Target Variable)'
    ]
}
df_legend = pd.DataFrame(legend_data)

#Save to Excel file
excel_file = os.path.join(current_folder, "cleaned_movie_data.xlsx")
print(f"Generating formatted Excel file: {excel_file}...")

with pd.ExcelWriter(excel_file, engine='xlsxwriter') as writer:
    df_clean.to_excel(writer, sheet_name='Data', index=False)
    df_legend.to_excel(writer, sheet_name='Legend', index=False)
    workbook = writer.book
    worksheet_data = writer.sheets['Data']
    worksheet_legend = writer.sheets['Legend']
    header_format = workbook.add_format({
        'bold': True,
        'text_wrap': True,
        'valign': 'top',
        'fg_color': '#1F4E78',
        'font_color': 'white',
        'border': 1
    })
    
    for col_num, value in enumerate(df_clean.columns.values):
        worksheet_data.write(0, col_num, value, header_format)
    worksheet_data.set_column('A:A', 35)
    worksheet_data.set_column('B:G', 15)
    
    for col_num, value in enumerate(df_legend.columns.values):
        worksheet_legend.write(0, col_num, value, header_format)
    worksheet_legend.set_column('A:A', 20)
    worksheet_legend.set_column('B:B', 70)