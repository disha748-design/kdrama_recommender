import streamlit as st
import pandas as pd
from recommender import df, similarity

st.set_page_config(page_title="K-Drama Recommender", layout="centered")

st.title("🎬 K-Drama Recommendation System")
st.write("Select a K-Drama you last watched and a genre you want to watch next!")

# Dropdown for last watched drama
selected_drama = st.selectbox("Choose your last watched K-Drama", df['Name'].sort_values().values)

# Dropdown for preferred genre (only unique genres from dataset)
preferred_genre = st.selectbox("Select your preferred genre", sorted(df['Genre'].dropna().unique()))

if st.button("Recommend"):
    # Find index of last watched drama
    index = df[df['Name'] == selected_drama].index[0]
    scores = list(enumerate(similarity[index]))
    
    # Sort by similarity descending
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:]  # skip the drama itself
    
    # Filter by preferred genre
    recommended = []
    for i, score in sorted_scores:
        if preferred_genre.lower() in str(df.iloc[i]['Genre']).lower():
            recommended.append((df.iloc[i]['Name'], score))
        if len(recommended) >= 5:
            break

    # Display recommendations
    st.subheader(f"Recommendations based on **{selected_drama}** and genre **{preferred_genre}**:")
    if recommended:
        for name, score in recommended:
            st.write(f"- 🎞️ {name} (similarity: {score:.3f})")
    else:
        st.write("No recommendations found matching this genre.")
