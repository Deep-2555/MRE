from flask import Flask, render_template, request, send_file, jsonify
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from collections import Counter
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')

app = Flask(__name__, static_folder='static', template_folder='templates')

class MovieRecommendationEngine:
    def __init__(self, data_file):
        self.data_file = data_file
        self.df = None
        self.similarity_matrix = None
        self.user_profiles = {}
        self.clusters = None
        self.cluster_model = None
        self.load_data()
        self.preprocess_data()
    
    def load_data(self):
        self.df = pd.read_csv(self.data_file, delimiter="\t")
        self.df.fillna("", inplace=True)
    
    def preprocess_data(self):
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(self.df['Genres'] + " " + self.df['Description'])
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # Add clustering for visualization
        if tfidf_matrix.shape[0] > 2:  # Only if we have enough data
            pca = PCA(n_components=2)
            reduced_features = pca.fit_transform(tfidf_matrix.toarray())
            self.df['x'] = reduced_features[:, 0]
            self.df['y'] = reduced_features[:, 1]
            
            # Create clusters
            n_clusters = min(5, len(self.df) // 10) if len(self.df) > 10 else 2
            self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42)
            self.clusters = self.cluster_model.fit_predict(tfidf_matrix.toarray())
            self.df['cluster'] = self.clusters
    
    def visualize_top_movies(self):
        plt.figure(figsize=(10, 6))
        top_movies = self.df.sort_values(by='Rating', ascending=False).head(10)
        
        # Create a colorful bar plot
        ax = sns.barplot(data=top_movies, x='Rating', y='Title', palette='viridis')
        
        # Add rating values on bars
        for i, v in enumerate(top_movies['Rating']):
            ax.text(v + 0.1, i, f"{v:.1f}", va='center')
            
        plt.xlabel('Rating', fontsize=12)
        plt.ylabel('Movie Title', fontsize=12)
        plt.title('Top Rated Movies', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save to file
        image_path = 'static/top_movies.png'
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        return image_path
    
    def visualize_genres(self):
        # Extract and count genres
        all_genres = []
        for genres in self.df['Genres'].str.split():
            all_genres.extend([g for g in genres if g])
        
        genre_counts = Counter(all_genres).most_common(8)
        genres = [g[0] for g in genre_counts]
        counts = [g[1] for g in genre_counts]
        
        # Create visualization
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(x=genres, y=counts, palette='plasma')
        
        # Add count values on bars
        for i, v in enumerate(counts):
            ax.text(i, v + 0.5, str(v), ha='center')
            
        plt.xlabel('Genre', fontsize=12)
        plt.ylabel('Number of Movies', fontsize=12)
        plt.title('Most Common Movie Genres', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save to file
        image_path = 'static/genre_distribution.png'
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        return image_path
    
    def visualize_ratings_distribution(self):
        plt.figure(figsize=(10, 6))
        
        # Create histogram with KDE
        ax = sns.histplot(self.df['Rating'], kde=True, bins=20, color='purple')
        
        plt.xlabel('Rating', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution of Movie Ratings', fontsize=16, fontweight='bold')
        
        # Add statistics
        mean_rating = self.df['Rating'].mean()
        median_rating = self.df['Rating'].median()
        
        plt.axvline(mean_rating, color='red', linestyle='--', label=f'Mean: {mean_rating:.2f}')
        plt.axvline(median_rating, color='green', linestyle='-.', label=f'Median: {median_rating:.2f}')
        plt.legend()
        
        plt.tight_layout()
        
        # Save to file
        image_path = 'static/ratings_distribution.png'
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        return image_path
    
    def visualize_genre_performance(self, genre):
        genre_movies = self.df[self.df['Genres'].str.contains(genre, case=False, na=False)]
        
        if len(genre_movies) < 2:
            return None
            
        plt.figure(figsize=(10, 6))
        
        # Sort by rating
        genre_movies_sorted = genre_movies.sort_values(by='Rating', ascending=False).head(10)
        
        # Create bar chart
        ax = sns.barplot(data=genre_movies_sorted, x='Rating', y='Title', palette='coolwarm')
        
        # Add rating values
        for i, v in enumerate(genre_movies_sorted['Rating']):
            ax.text(v + 0.1, i, f"{v:.1f}", va='center')
            
        plt.xlabel('Rating', fontsize=12)
        plt.ylabel('Movie Title', fontsize=12)
        plt.title(f'Top Rated {genre.title()} Movies', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save to buffer
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        plt.close()
        
        # Convert to base64 for embedding
        image_png = buffer.getvalue()
        buffer.close()
        encoded = base64.b64encode(image_png).decode('utf-8')
        
        return f"data:image/png;base64,{encoded}"
    
    def genre_based_recommendation(self, genre):
        genre_movies = self.df[self.df['Genres'].str.contains(genre, case=False, na=False)].sort_values(by='Rating', ascending=False).head(10)
        return genre_movies[['Title', 'Rating', 'Year', 'Director']].to_dict(orient='records')
    
    def recommend_movies(self, movie_title):
        matching_movies = self.df[self.df['Title'].str.contains(movie_title, case=False, na=False)]
        
        if matching_movies.empty:
            return []
            
        # Get the first match if exact match not found
        if movie_title not in self.df['Title'].values:
            movie_title = matching_movies.iloc[0]['Title']
            
        idx = self.df.index[self.df['Title'] == movie_title][0]
        similar_movies = list(enumerate(self.similarity_matrix[idx]))
        similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)[1:11]
        recommendations = [self.df.iloc[i[0]][['Title', 'Rating', 'Year', 'Director', 'Genres']].to_dict() for i in similar_movies]
        return recommendations, movie_title
    
    def export_recommendations(self, filename='static/recommendations.csv'):
        self.df[['Title', 'Genres', 'Rating', 'Year', 'Director']].to_csv(filename, index=False)
        return filename
    
    def get_all_genres(self):
        all_genres = set()
        for genres in self.df['Genres'].str.split():
            all_genres.update([g for g in genres if g])
        return sorted(list(all_genres))

# Initialize recommendation engine
recommendation_engine = MovieRecommendationEngine('movie_data.txt')

@app.route('/')
def home():
    # Pre-generate some visualizations
    recommendation_engine.visualize_top_movies()
    recommendation_engine.visualize_genres()
    recommendation_engine.visualize_ratings_distribution()
    
    # Get all genres for dropdown
    genres = recommendation_engine.get_all_genres()
    return render_template('index.html', genres=genres)

@app.route('/top_movies')
def top_movies():
    image_path = recommendation_engine.visualize_top_movies()
    ratings_dist = recommendation_engine.visualize_ratings_distribution()
    genres_dist = recommendation_engine.visualize_genres()
    
    return render_template('result.html', 
                           image=image_path, 
                           ratings_dist=ratings_dist,
                           genres_dist=genres_dist)

@app.route('/recommend', methods=['GET'])
def recommend():
    movie_title = request.args.get('movie')
    recommendations, actual_title = recommendation_engine.recommend_movies(movie_title)
    
    # Generate related genres for each recommendation
    for rec in recommendations:
        rec['Genres'] = rec['Genres'].replace(' ', ', ')
    
    return render_template('recommend.html', 
                           recommendations=recommendations, 
                           movie=actual_title,
                           original_query=movie_title)

@app.route('/genre', methods=['GET'])
def genre():
    genre = request.args.get('genre')
    movies = recommendation_engine.genre_based_recommendation(genre)
    genre_image = recommendation_engine.visualize_genre_performance(genre)
    
    return render_template('genre.html', 
                           movies=movies, 
                           genre=genre,
                           genre_image=genre_image)

@app.route('/genre_graphs')
def genre_graphs():
    genre_images = {}
    
    # Get top genres
    all_genres = []
    for genres in recommendation_engine.df['Genres'].str.split():
        all_genres.extend([g for g in genres if g])
    
    top_genres = [g[0] for g in Counter(all_genres).most_common(5)]
    
    # Generate visualizations for each genre
    for genre in top_genres:
        genre_images[genre] = recommendation_engine.visualize_genre_performance(genre)
    
    return render_template('genre_graphs.html', genre_images=genre_images)

@app.route('/download')
def download():
    file_path = recommendation_engine.export_recommendations()
    return send_file(file_path, as_attachment=True)

@app.route('/search_suggestions', methods=['GET'])
def search_suggestions():
    query = request.args.get('query', '').lower()
    
    if not query or len(query) < 2:
        return jsonify([])
        
    # Find matching movie titles
    matching_titles = recommendation_engine.df[
        recommendation_engine.df['Title'].str.lower().str.contains(query)
    ]['Title'].tolist()
    
    # Limit to top 5 suggestions
    return jsonify(matching_titles[:5])

if __name__ == '__main__':
    if not os.path.exists('static'):
        os.makedirs('static')
    app.run(debug=True)
