# -*- coding: utf-8 -*-
"""
STEP 04: Train Article Group Classifier

This script performs the following tasks:
1. Loads preprocessed data and cluster information
2. Labels articles based on cluster relevance
3. Trains an ElasticNet classifier to predict article relevance
4. Predicts relevance for unlabeled articles
5. Categorizes articles as Relevant, Irrelevant, or Borderline
6. Samples articles from each category for review

The process involves:
- Using cluster information to label a subset of articles
- Training a classifier on labeled data
- Applying the classifier to unlabeled data
- Using a combination of ML predictions, cluster coherence, and distances to centroids for final categorization

Output:
- Prints performance metrics of the classifier
- Displays samples of articles from each category (Relevant, Borderline, Irrelevant)

Requirements:
- Preprocessed document-term matrix and LSA components
- Cluster information from previous steps
- Configuration file with necessary parameters

Created on Sat Apr 14 15:47:29 2018
@author: Felix Pichardo (original)
"""

import sys
import os
import os.path as op
import re
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *


# Fixed class ids. Every probability array in this script uses these columns,
# so the meaning of column 0/1/2 never depends on which labels happen to exist.
CLASS_IDS = {'irrelevant': 0, 'relevant': 1, 'borderline': 2}
N_CLASSES = len(CLASS_IDS)


def min_max_normalize(x):
    if isinstance(x, pd.Series):
        return (x - x.min()) / (x.max() - x.min())
    else:
        return MinMaxScaler().fit_transform(x.reshape(-1, 1)).flatten()

def normalize_values(coherences):
    """Normalize coherence values."""
    max_value = max(coherences.values())
    return {key: value / max_value for key, value in coherences.items()}

def load_data_and_clusters(config):
    """Load data, preprocessed abstracts, and cluster information."""
    data = load_data(config, clustered_data=True)
    data.reset_index(drop=True, inplace=True)
    
    preprocess_pickle_filename = normalize_path(config.get('preprocess_pickle', './data/text_analysis/large_files/preprocessed_abstracts.pickle'))
    latent_sa, doc_term_mat_xfm, terms = load_from_pickle(preprocess_pickle_filename)
    
    cluster_pickle = op.join('data', 'cluster_abstracts.pickle')
    with open(cluster_pickle, 'rb') as p:
        group_centroids, merged_clusters_info, updated_clusters_dtm_rows, \
            updated_cluster_names, updated_cluster_titles, sorted_all_coherences = \
                pickle.load(p)
    
    return data, latent_sa, doc_term_mat_xfm, terms, group_centroids, merged_clusters_info, sorted_all_coherences

def label_articles(data, relevant_clusters, irrelevant_clusters, borderline_clusters):
    data['label'] = 'unknown'  # Default label
    cluster_str = data['cluster'].astype(str)
    for cluster in relevant_clusters:
        data.loc[cluster_str == cluster, 'label'] = 'relevant'
    for cluster in irrelevant_clusters:
        data.loc[cluster_str == cluster, 'label'] = 'irrelevant'
    for cluster in borderline_clusters:
        data.loc[cluster_str == cluster, 'label'] = 'borderline'
    
    print("Training labels from your cluster review:")
    print(data['label'].value_counts().to_string())
    return data

def prepare_features(data, doc_term_mat_xfm, group_centroids, normalized_coherences, relevant_clusters):
    """Prepare features for the classifier."""
    for cluster_id, centroid in group_centroids.items():
        indices = merged_clusters_info[cluster_id]['indices']
        data.loc[indices, 'distance_to_centroid'] = cosine_distances(doc_term_mat_xfm[indices], centroid.reshape(1, -1)).flatten()
        data.loc[indices, 'coherence_weight'] = normalized_coherences[cluster_id]
    
    # Add similarity to relevant clusters feature
    relevant_indices = data[data['cluster'].astype(str).isin(relevant_clusters)].index
    
    if len(relevant_indices) > 0:
        relevant_vectors = doc_term_mat_xfm[relevant_indices]
        similarities = cosine_similarity(doc_term_mat_xfm, relevant_vectors)
        max_similarities = similarities.max(axis=1)
    else:
        print("Warning: no clusters were marked Relevant (R); similarity-to-relevant feature set to 0.")
        max_similarities = np.zeros(doc_term_mat_xfm.shape[0])
    
    features = np.hstack([
        doc_term_mat_xfm, 
        data[['distance_to_centroid', 'coherence_weight']].fillna(0).values,
        max_similarities.reshape(-1, 1)
    ])
    
    # Explicit mapping (a LabelEncoder sorts alphabetically, which scrambled the
    # probability columns relative to how combine_predictions reads them)
    labels = data['label'].map(CLASS_IDS).fillna(-1).astype(int).values
    known_mask = (labels != -1)
    
    return features, labels, known_mask


def predict_proba_fixed(model, X):
    """predict_proba with columns always in CLASS_IDS order (missing classes = 0)."""
    proba = np.zeros((X.shape[0], N_CLASSES))
    proba[:, model.classes_.astype(int)] = model.predict_proba(X)
    return proba


def build_model(name, classifier, random_state_clf, n_estimators, max_samples, max_features):
    """Fresh (unfitted) model; everything except LogisticRegression is bagged."""
    if name == 'lr':
        return clone(classifier)
    return BaggingClassifier(
        estimator=clone(classifier),
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        random_state=random_state_clf
    )


def train_multiple_classifiers(features, labels, known_mask, random_state_clf, n_splits=5, n_estimators=10, max_samples=0.8, max_features=0.8):
    """
    Returns one (n_articles x 3) probability array per classifier:
    - articles with a cluster label get out-of-fold predictions (never predicted by a model trained on them)
    - articles without a label get predictions from a model trained on all labeled articles
    """
    classifiers = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=random_state_clf)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=random_state_clf)),
        ('svm', SVC(probability=True, random_state=random_state_clf)),
        ('nb', GaussianNB()),
        ('lr', LogisticRegression(random_state=random_state_clf)),
        ('dt', DecisionTreeClassifier(random_state=random_state_clf)),
        ('clf', OneVsRestClassifier(RandomForestClassifier(n_estimators=100, random_state=random_state_clf)))
    ]
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state_clf)
    
    known_idx = np.where(known_mask)[0]
    unknown_idx = np.where(~known_mask)[0]
    X_known, y_known = features[known_idx], labels[known_idx]
    
    all_predictions = []
    f1_scores = []
    for name, classifier in classifiers:
        predictions = np.zeros((len(features), N_CLASSES))
        all_y_test = []
        all_y_pred = []
        
        for train_index, test_index in skf.split(X_known, y_known):
            X_train, X_test = X_known[train_index], X_known[test_index]
            y_train, y_test = y_known[train_index], y_known[test_index]
            
            model = build_model(name, classifier, random_state_clf, n_estimators, max_samples, max_features)
            model.fit(X_train, y_train)
            
            # Place fold predictions at the articles' real row positions
            predictions[known_idx[test_index]] = predict_proba_fixed(model, X_test)
            all_y_test.extend(y_test)
            all_y_pred.extend(model.predict(X_test))
        
        # Articles in clusters you didn't label: train on all labeled articles, then predict
        if len(unknown_idx) > 0:
            model = build_model(name, classifier, random_state_clf, n_estimators, max_samples, max_features)
            model.fit(X_known, y_known)
            predictions[unknown_idx] = predict_proba_fixed(model, features[unknown_idx])
        
        # Calculate and print performance metrics
        accuracy = accuracy_score(all_y_test, all_y_pred)
        precision = precision_score(all_y_test, all_y_pred, average='weighted')
        recall = recall_score(all_y_test, all_y_pred, average='weighted')
        f1 = f1_score(all_y_test, all_y_pred, average='weighted')
        f1_scores.append(f1)

        print(f"Classifier: {name}")
        print(f"Accuracy: {accuracy:.2f}")
        print(f"Precision: {precision:.2f}")
        print(f"Recall: {recall:.2f}")
        print(f"F1 Score: {f1:.2f}")
        print("--------------------")
        
        all_predictions.append(predictions)
    
    return all_predictions, f1_scores


def combine_predictions(all_predictions, features, group_centroids, normalized_coherences, doc_term_mat_xfm, irrelevant_clusters, f1_scores):
    # Calculate weights based on F1 scores
    weights = calculate_weights(f1_scores)
    
    # Weighted average of predictions
    weighted_predictions = np.average(all_predictions, axis=0, weights=weights)
    
    # Every row already holds a prediction (see train_multiple_classifiers)
    prediction_df = pd.DataFrame(index=range(doc_term_mat_xfm.shape[0]))
    prediction_df['prob_irrelevant'] = weighted_predictions[:, CLASS_IDS['irrelevant']]
    prediction_df['prob_relevant'] = weighted_predictions[:, CLASS_IDS['relevant']]
    prediction_df['prob_borderline'] = weighted_predictions[:, CLASS_IDS['borderline']]
    
    prediction_df['classifier_score'] = prediction_df['prob_relevant'] - prediction_df['prob_irrelevant']
    
    # Add distance to nearest irrelevant centroid and its coherence
    irrelevant_centroids = {cid: group_centroids[cid] for cid in group_centroids.keys() if str(cid) in irrelevant_clusters}
    prediction_df['sim_to_nearest_irrelevant_centroid'] = -np.inf
    prediction_df['nearest_irrelevant_centroid_coherence'] = 0
    
    for cluster_id, centroid in irrelevant_centroids.items():
        sims = cosine_similarity(doc_term_mat_xfm, centroid.reshape(1, -1)).flatten()
        mask = sims > prediction_df['sim_to_nearest_irrelevant_centroid']
        prediction_df.loc[mask, 'sim_to_nearest_irrelevant_centroid'] = sims[mask]
        prediction_df.loc[mask, 'nearest_irrelevant_centroid_coherence'] = normalized_coherences.get(cluster_id, 0)
    
    # No irrelevant clusters -> no penalty (instead of -inf -> NaN)
    prediction_df['sim_to_nearest_irrelevant_centroid'] = prediction_df['sim_to_nearest_irrelevant_centroid'].replace(-np.inf, 0)
    
    # Negative similarity ** (1/8) is NaN, which used to zero out final_score and push
    # articles that are *unlike* every irrelevant cluster into 'Irrelevant'. Clip at 0.
    irrelevant_penalty = (
        prediction_df['sim_to_nearest_irrelevant_centroid'].clip(lower=0) *
        prediction_df['nearest_irrelevant_centroid_coherence']
    )**(1/8)
    
    # Calculate final score
    prediction_df['final_score'] = (
        min_max_normalize(prediction_df['classifier_score']) * 0.5 +
        min_max_normalize(prediction_df['prob_relevant'] - irrelevant_penalty) * 0.5
    )
    
    # Handle any potential NaN values in the final_score
    prediction_df['final_score'] = prediction_df['final_score'].fillna(0)
    
    return prediction_df

def calculate_weights(f1_scores):
    total = sum(f1_scores)
    return [score / total for score in f1_scores]


def categorize_articles(prediction_df, random_state_clf):
    mean_score = prediction_df['final_score'].mean()
    std_score = prediction_df['final_score'].std()
    lower_threshold = mean_score - std_score
    upper_threshold = mean_score + std_score

    kmeans = KMeans(n_clusters=3, random_state=random_state_clf, n_init = 10).fit(prediction_df[['final_score']])
    centroids = kmeans.cluster_centers_.flatten()
    sorted_centroids = np.sort(centroids)

    final_lower_threshold = (lower_threshold + sorted_centroids[0]) / 2
    final_upper_threshold = (upper_threshold + sorted_centroids[-1]) / 2

    prediction_df['category'] = np.where(
        prediction_df['final_score'] <= final_lower_threshold, 'Irrelevant',
        np.where(prediction_df['final_score'] >= final_upper_threshold, 'Relevant', 'Borderline')
    )

    return prediction_df

def sample_articles(unlabeled_data):
    """Sample articles from each category."""
    relevant_sample = unlabeled_data[unlabeled_data['category'] == 'Relevant'][['title', 'abstract']].sample(5)
    borderline_sample = unlabeled_data[unlabeled_data['category'] == 'Borderline'][['title', 'abstract']].sample(5)
    irrelevant_sample = unlabeled_data[unlabeled_data['category'] == 'Irrelevant'][['title', 'abstract']].sample(5)

    print("Relevant Articles Sample:\n", relevant_sample)
    print("\nBorderline Articles Sample:\n", borderline_sample)
    print("\nIrrelevant Articles Sample:\n", irrelevant_sample)


def export_categorized_data(categorized_data, config):
    """
    Export categorized data to a CSV file for user editing, with improved prepopulated user judgments.
    
    Args:
    categorized_data (pd.DataFrame): The DataFrame containing categorized article data.
    config (dict): Configuration dictionary containing user supplied parameters.
    
    Returns:
    None
    """
    output_file = normalize_path(config.get('categorized_data_file', './data/text_analysis/categorized_articles.csv'))
    use_search_query = config_bool(config, 'use_search_query', False)
    
    # Select the required columns
    columns_to_export = [
        'orig_index', 'title', 'year', 'journal', 'issn', 'volume', 'issue', 
        'pages', 'authors', 'language', 'abstract', 'doi', 'keywords', 
        'orig_abstract', 'label', 'final_score', 'category'
    ]
    
    # Create a new DataFrame with selected columns
    export_df = categorized_data[columns_to_export].copy()
    
    # Sort the DataFrame by final_score in ascending order
    export_df = export_df.sort_values('final_score', ascending=True)
    
    # Calculate the median final_score for borderline cases
    borderline_median = export_df[export_df['category'] == 'Borderline']['final_score'].median()
    
    # Process search query if enabled in config
    if use_search_query:
        search_query_file = normalize_path(config.get('search_query_file', './search_query.txt'))
        query_blocks = process_search_terms(search_query_file)
    
    query_overrides = 0
    
    # Add a new column for user judgment and prepopulate based on category and final_score
    def assign_judgment(row):
        nonlocal query_overrides
        if row['category'] == 'Irrelevant':
            if use_search_query:
                article_text = f"{row['title']} {row['journal']} {row['orig_abstract']} {row['keywords']}"
                if article_matches_query(article_text, query_blocks):
                    query_overrides += 1
                    return 'K'  # Keep if the title/abstract/keywords satisfy the full search query
            return 'D'
        elif row['category'] == 'Relevant':
            return 'K'
        else:  # Borderline
            return 'D' if row['final_score'] < borderline_median else 'K'
    
    export_df['user_judgment'] = export_df.apply(assign_judgment, axis=1)
    
    # Reorder columns to put user_judgment at the end
    columns_to_export.remove('title')
    columns_order = columns_to_export + ['user_judgment', 'title']
    export_df = export_df[columns_order]
    
    # Export to CSV
    export_df.to_csv(output_file, index=False)
    
    print(f"Data exported to {output_file}")
    print(f"User judgments prepopulated:")
    print("- 'D' for Irrelevant")
    print("- 'K' for Relevant")
    print("- 'D' for Borderline cases with final_score below the median")
    print("- 'K' for Borderline cases with final_score above or equal to the median")
    if use_search_query:
        print(f"- 'K' for Irrelevant cases that satisfy the full search query ({query_overrides} articles)")


def get_user_defined_clusters(config):
    """
    Read the user-defined cluster judgments from a CSV file and return lists of
    relevant, irrelevant, and borderline clusters as individual cluster names.

    Args:
    config (dict): Configuration dictionary containing the file path.

    Returns:
    tuple: Lists of relevant, irrelevant, and borderline clusters as individual cluster names.
    """
    file_path = config.get('cluster_judgments_file', 'data/text_review_clusters.csv')

    def process_cluster_id(cluster_id):
        if isinstance(cluster_id, (int, float)) or (isinstance(cluster_id, str) and not cluster_id.startswith('merged')):
            return [str(int(cluster_id))]
        elif isinstance(cluster_id, str) and cluster_id.startswith('merged'):
            return [num for num in cluster_id.split('_')[1:]]
        else:
            return []

    try:
        df = pd.read_csv(file_path)

        relevant_clusters = []
        irrelevant_clusters = []
        borderline_clusters = []

        for _, row in df.iterrows():
            cluster_id = row['cluster_id']
            judgment = row['user_judgment'].upper()
            
            cluster_names = process_cluster_id(cluster_id)
            
            if judgment == 'R':
                relevant_clusters.extend(cluster_names)
            elif judgment == 'I':
                irrelevant_clusters.extend(cluster_names)
            elif judgment == 'B':
                borderline_clusters.extend(cluster_names)

        return relevant_clusters, irrelevant_clusters, borderline_clusters

    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return [], [], []
    except pd.errors.EmptyDataError:
        print(f"Error: The file {file_path} is empty.")
        return [], [], []
    except KeyError as e:
        print(f"Error: The file is missing a required column: {e}")
        return [], [], []
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return [], [], []
    
def combine_data_and_predictions(data, categorized_data):
    """
    Combine the original data DataFrame with the categorized_data DataFrame.
    
    Args:
    data (pd.DataFrame): The original data DataFrame.
    categorized_data (pd.DataFrame): The DataFrame with predictions and categories.
    
    Returns:
    pd.DataFrame: Combined DataFrame with original data and new predictions/categories.
    """
    # Reset index of both DataFrames to ensure proper alignment
    data = data.reset_index(drop=True)
    categorized_data = categorized_data.reset_index(drop=True)
    
    # Combine the DataFrames
    combined_df = pd.concat([data, categorized_data], axis=1)
    
    # Remove duplicate columns if any
    combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()]
    
    return combined_df


def term_to_regex(term):
    """
    One search term/phrase -> regex.
    - must start at a word boundary (so 'IGT' no longer matches inside other words)
    - '*' is a wildcard for the rest of a word ('addict*' -> addict, addiction, addicts)
    - spaces/hyphens inside a phrase match either ('Expectation Valence' ~ 'Expectation-Valence')
    """
    words = [w for w in re.split(r'[\s\-]+', term) if w]
    parts = [re.escape(w).replace(r'\*', r'\w*') for w in words]
    return r'\b' + r'[\s\-]+'.join(parts)


def process_search_terms(file_path):
    """
    Parse a boolean search query of the form  (a OR b OR "c d") AND (e OR f*) AND ...
    into a list of AND-blocks, each a list of compiled OR-term regexes.
    Operators are case-insensitive; parentheses and curly quotes are tolerated.
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    content = content.replace('“', '"').replace('”', '"')
    content = content.replace('(', ' ').replace(')', ' ')
    
    # Pull out quoted phrases first so operators inside quotes are never split on
    phrases = []
    def stash(match):
        phrases.append(match.group(1))
        return f' __PHRASE{len(phrases) - 1}__ '
    content = re.sub(r'"([^"]*)"', stash, content)
    
    query_blocks = []
    for block in re.split(r'\bAND\b', content, flags=re.IGNORECASE):
        block_terms = []
        for term in re.split(r'\bOR\b', block, flags=re.IGNORECASE):
            term = term.strip()
            if not term:
                continue
            term = re.sub(r'__PHRASE(\d+)__', lambda m: phrases[int(m.group(1))], term).strip()
            if term:
                block_terms.append(re.compile(term_to_regex(term), re.IGNORECASE))
        if block_terms:
            query_blocks.append(block_terms)
    
    print(f"Search query parsed into {len(query_blocks)} AND-blocks with "
          f"{[len(b) for b in query_blocks]} OR-terms each")
    return query_blocks


def article_matches_query(article_text, query_blocks):
    """True only if every AND-block has at least one matching term."""
    return all(any(rx.search(article_text) for rx in block) for block in query_blocks)



config = load_user_config()
data, latent_sa, doc_term_mat_xfm, terms, group_centroids, merged_clusters_info, sorted_all_coherences = load_data_and_clusters(config)

# Set random state for reproducibility
random_state_clf = 42

# Get user-defined clusters
relevant_clusters, irrelevant_clusters, borderline_clusters = get_user_defined_clusters(config)

data = label_articles(data, relevant_clusters, irrelevant_clusters, borderline_clusters)

normalized_coherences = normalize_values(dict(sorted_all_coherences))

features, labels, known_mask = prepare_features(data, doc_term_mat_xfm, group_centroids, normalized_coherences, relevant_clusters)

all_predictions, f1_scores = train_multiple_classifiers(features, labels, known_mask, random_state_clf)

prediction_df = combine_predictions(all_predictions, features, group_centroids, normalized_coherences, doc_term_mat_xfm, irrelevant_clusters, f1_scores)

categorized_data = categorize_articles(prediction_df, random_state_clf)

combined_df = combine_data_and_predictions(data, categorized_data)

export_categorized_data(combined_df, config)

#sample_articles(categorized_data)