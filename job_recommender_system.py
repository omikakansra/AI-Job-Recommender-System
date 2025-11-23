import sys
import os
import re
import string
import csv
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. NLTK Setup
# Ensure stopwords are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# 2. File Paths (update the file accordingly)
BASE_DIR = "C:/Users/omika/Job-Recommender-System/"
job_post_skills_path = BASE_DIR + "linkedin_job_posts_skills.csv"
stopwords_path = BASE_DIR + "Recommender System/stopwords.txt"
job_seeker_path = BASE_DIR + "Recommender System/test_cases.csv"
output_file_path = BASE_DIR + "Recommender System/output_job_skills_match.csv"

print("Starting Job Recommender...")

# 3. Prepare Stopwords 
stopwords_nltk = list(stopwords.words("english"))
stopwords_txt = []

if os.path.exists(stopwords_path):
    with open(stopwords_path, "r") as f:
        stopwords_txt = list(f.read().splitlines())
else:
    print(f"Warning: Custom stopwords file not found at {stopwords_path}. Using NLTK defaults.")

# Create a set for fast O(1) lookups
stop_words_set = set(stopwords_nltk + stopwords_txt)

# 4. Cleaning Function 
# Pre-calculate translation table for removing punctuation 
translator = str.maketrans('', '', string.punctuation)

def clean_tokenize_skills(skills):
    """
    Cleans a raw skills string and returns a single string of processed tokens.
    Example: "Python, SQL, Machine Learning" to "python sql machine learning"
    """
    # Handle missing values (NaN or None)
    if pd.isna(skills) or skills == "":
        return ""
    
    # 1. Convert to string and remove non-letters (keep spaces)
    skills = str(skills).lower()
    skills = re.sub(r'[^a-z\s]', ' ', skills) 
    
    # 2. Tokenize (split by space)
    tokens = skills.split()
    
    # 3. Remove stopwords and short words (length < 2)
    cleaned_tokens = [
        word for word in tokens 
        if word not in stop_words_set and len(word) > 1
    ]
    
    # 4. Join back into a string (Required for Scikit-Learn Vectorizer)
    return " ".join(cleaned_tokens)

# 5. Load and Process Job Data 
print("Loading Job Data...")
if not os.path.exists(job_post_skills_path):
    print(f"ERROR: Could not find job data file at {job_post_skills_path}")
    sys.exit(1)

# Read CSV using Pandas
df_jobs = pd.read_csv(job_post_skills_path)
print(f"Loaded {len(df_jobs)} job postings.")

# Fill NaNs to prevent errors during processing
df_jobs = df_jobs.where(pd.notnull(df_jobs), None)

print("Cleaning job skills text...")
# Apply the cleaning function to the 'job_skills' column
df_jobs['processed_text'] = df_jobs['job_skills'].apply(clean_tokenize_skills)

# 6. TF-IDF Vectorization 
print("Building TF-IDF Matrix...")
# TfidfVectorizer converts text to numerical vectors
# min_df=2 means ignore words that appear in less than 2 documents (removes rare typos)
tfidf_vectorizer = TfidfVectorizer(min_df=2)

# Learn vocabulary and transform job data
tfidf_matrix_jobs = tfidf_vectorizer.fit_transform(df_jobs['processed_text'])
print(f"Matrix Shape: {tfidf_matrix_jobs.shape} (Rows, Unique Words)")

# 7. Load and Process User Queries
print("Loading User Queries...")
if not os.path.exists(job_seeker_path):
    print(f"ERROR: Could not find test cases file at {job_seeker_path}")
    sys.exit(1)

df_queries = pd.read_csv(job_seeker_path)
df_queries = df_queries.where(pd.notnull(df_queries), None)

# Clean user skills using the SAME function
df_queries['processed_text'] = df_queries['job_skills'].apply(clean_tokenize_skills)

# Transform user skills using the SAME vectorizer (do not fit again!)
tfidf_matrix_queries = tfidf_vectorizer.transform(df_queries['processed_text'])

# 8. Matching Logic 
print("Calculating Matches...")
results = []

# Iterate through each user query
for idx, user_row in df_queries.iterrows():
    user_sn = user_row['sn']
    print(f"Processing Query: {user_sn}")
    
    # A. Filtering (City, Country, Level, Type) 
    # Start with all jobs selected (True)
    mask = pd.Series([True] * len(df_jobs))
    
    # Apply filters if they exist in the test case
    if pd.notna(user_row.get('search_city')) and user_row['search_city'] != "":
        mask &= (df_jobs['search_city'] == user_row['search_city'])
        
    if pd.notna(user_row.get('search_country')) and user_row['search_country'] != "":
        mask &= (df_jobs['search_country'] == user_row['search_country'])
        
    if pd.notna(user_row.get('job_level')) and user_row['job_level'] != "":
        mask &= (df_jobs['job_level'] == user_row['job_level'])
        
    if pd.notna(user_row.get('job_type')) and user_row['job_type'] != "":
        mask &= (df_jobs['job_type'] == user_row['job_type'])
    
    # Get the jobs that passed the filters
    candidate_jobs = df_jobs[mask]
    
    if candidate_jobs.empty:
        print(f"  -> No jobs found matching location/type filters.")
        continue

    # B. Cosine Similarity 
    # Get the TF-IDF vectors for ONLY the filtered jobs
    candidate_indices = candidate_jobs.index
    candidate_vectors = tfidf_matrix_jobs[candidate_indices]
    
    # Get the user's vector
    user_vector = tfidf_matrix_queries[idx]
    
    # Calculate similarity (User Vector vs Candidate Vectors)
    similarity_scores = cosine_similarity(user_vector, candidate_vectors).flatten()
    
    # C. Ranking
    # Add scores to a copy of the candidates DataFrame
    ranked_candidates = candidate_jobs.copy()
    ranked_candidates['similarity_score'] = similarity_scores
    
    # Sort by score (highest first) and take top 5
    top_5_jobs = ranked_candidates.sort_values(by='similarity_score', ascending=False).head(5)
    
    # D. Format Output 
    rank_counter = 1
    for _, job_row in top_5_jobs.iterrows():
        result_row = {
            "query_sn": user_sn,
            "users_skills": user_row['job_skills'],
            "job_suitability_rank": rank_counter,
            "job_link_id": job_row.get('job_link', ''),
            "job_title": job_row.get('job_title', ''),
            "company": job_row.get('company', ''),
            "job_location": job_row.get('job_location', ''),
            "job_level": job_row.get('job_level', ''),
            "job_type": job_row.get('job_type', ''),
            "job_skills": job_row.get('job_skills', ''),
            "similarity_score": round(job_row['similarity_score'], 4)
        }
        results.append(result_row)
        rank_counter += 1

# 9. Write Results 
if results:
    # Get column names from the first result
    keys = results[0].keys()
    try:
        with open(output_file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)
        print(f"SUCCESS: Results written to {output_file_path}")
    except Exception as e:
        print(f"ERROR writing file: {e}")
else:
    print("No matches found for any test case.")