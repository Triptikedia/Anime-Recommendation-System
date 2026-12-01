import streamlit as st
import pandas as pd
import joblib
# Load dataset
anime = pd.read_csv('anime_cleaned.csv')

# Load saved files
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

cv = CountVectorizer()
genre_matrix = cv.fit_transform(anime['genre'])

similarity = cosine_similarity(genre_matrix, dense_output=False)

indices = pd.Series(anime.index, index=anime['name'])
def recommend_anime(anime_name):

    if anime_name not in indices:
        return None

    index = indices[anime_name]

    distances = similarity[index].toarray().flatten()

    anime_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    anime_list = anime_list[1:6]

    recommendations = []

    for i in anime_list:
        recommendations.append({
            'Anime Name': anime.iloc[i[0]]['name'],
            'Similarity Score': round(i[1], 3)
        })

    return pd.DataFrame(recommendations)
# Page configuration
st.set_page_config(
    page_title="Anime Recommendation System",
    page_icon="🎌"
)

# App title
st.title("🎌 Anime Recommendation System")

st.write("Find anime recommendations based on your favourite anime!")
anime_list = anime['name'].tolist()

selected_anime = st.selectbox(
    "Select your favourite anime:",
    anime_list
)
if st.button("Recommend Anime"):

    recommendations = recommend_anime(selected_anime)

    if recommendations is not None:
        st.subheader("Top 5 Recommended Anime")
        st.dataframe(recommendations, use_container_width=True)

    else:
        st.warning("Anime not found in the dataset.")