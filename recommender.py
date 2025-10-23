# recommender.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the dataset
df = pd.read_csv('data/kdrama_data.csv')

# Keep only useful columns
df = df[['Name', 'Genre', 'Tags', 'Synopsis', 'Cast']]

# Fill missing values with empty strings
for col in ['Genre', 'Tags', 'Synopsis', 'Cast']:
    df[col] = df[col].fillna('')

# Combine all textual info into one column
df['combined'] = (
    df['Genre'].fillna('') + ' ' +
    df['Tags'].fillna('') + ' ' +
    df['Cast'].fillna('') + ' ' +
    df['Synopsis'].fillna('')
)


# Vectorize the combined text using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['combined'])

# Compute cosine similarity between all dramas
similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)


def create_similarity(df):
    vec = TfidfVectorizer(stop_words='english')

    genre_vec = vec.fit_transform(df['Genre'].fillna(''))
    cast_vec = vec.fit_transform(df['Cast'].fillna(''))
    tag_vec = vec.fit_transform(df['Tags'].fillna(''))
    synopsis_vec = vec.fit_transform(df['Synopsis'].fillna(''))

    similarity = (
        0.4 * cosine_similarity(genre_vec) +
        0.3 * cosine_similarity(cast_vec) +
        0.3 * cosine_similarity(tag_vec)
    )
    return similarity

# Recommendation function
def recommend(drama_name, top_n=5):
    if drama_name not in df['Name'].values:
        print("Drama not found! Please check the spelling.")
        return
    index = df[df['Name'] == drama_name].index[0]
    scores = list(enumerate(similarity[index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    print(f"\n🎬 Recommendations for '{drama_name}':\n")
    for i, score in sorted_scores:
        print(f"- {df.iloc[i]['Name']} (similarity: {score:.3f})")

# Run interactively
if __name__ == "__main__":
    print("Available K-Dramas:")
    print(df['Name'].head(10).to_list())
    user_input = input("\nEnter a K-Drama name: ")
    recommend(user_input)
