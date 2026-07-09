# Content-Based Movie Recommendation Engine

A web application built with Flask that recommends movies based on user preferences. It uses Natural Language Processing (TF-IDF) and Cosine Similarity to find movies with similar genres and descriptions, and KMeans clustering for data visualization.

## Features
* **Smart Recommendations:** Recommends 10 similar movies based on a search query.
* **Genre Analysis:** Browse movies by genre and view performance breakdowns.
* **Data Visualization:** Automatically generates Seaborn and Matplotlib graphs showing top-rated movies, genre distribution, and rating histograms.
* **Export:** Download your custom recommendations as a CSV file.
* **Live Search Suggestions:** Auto-completes movie titles as you type.

## Tech Stack
* **Backend:** Python, Flask
* **Machine Learning / Data:** Scikit-Learn (TF-IDF, Cosine Similarity, PCA, KMeans), Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Frontend:** HTML/CSS (Jinja2 Templates)

## How to Run Locally
1. Clone this repository.
2. Install the required dependencies: `pip install flask pandas numpy matplotlib seaborn scikit-learn`
3. Run the application: `python app.py`
4. Open your browser and navigate to `http://127.0.0.1:5000/`