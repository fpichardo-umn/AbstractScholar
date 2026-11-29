# -*- coding: utf-8 -*-
"""
STEP 03: Define Clusters

This script performs clustering of scientific articles based on their abstracts using k-means clustering algorithm and LSA. 

The process is as follows:
1. Load preprocessed data, including the document-term matrix and LSA components.
2. Calculate initial cluster coherence scores and identify high-scoring clusters.
3. Attempt to merge lower-scoring clusters if applicable.
4. Recalculate coherence scores for merged clusters.
5. Combine high-scoring original clusters with successful merged clusters.
6. Extract top terms for each final cluster.
7. Identify exemplar and most relevant articles for each cluster.
8. Save cluster information and sample data.

Clustering process:
The script uses a combination of k-means clustering and Latent Semantic Analysis (LSA) to group articles. 
It calculates coherence scores for clusters based on size, tightness (how close the articles are to
their centroid), silhouette scores, and graph clustering coefficients. High-scoring clusters are preserved, while lower-scoring clusters 
may be merged if they meet certain similarity criteria.

Cluster merging:
Merging is attempted for clusters below the initial coherence threshold. The process uses cosine 
similarity to identify potential merge candidates. Merged clusters are only kept if they meet 
a new coherence threshold.

Final cluster selection:
The final set of clusters includes both high-scoring original clusters and any successful merged 
clusters that meet the coherence threshold.

Output:
The script generates several output files:
- 'cluster_info.txt': Contains information about each cluster, including top terms and exemplars.
- 'clustered_sample.txt': A subset of the original dataset with cluster assignments.
- 'cluster_abstracts.pickle': Pickled data containing detailed cluster information for further analysis.
Output:
- 'text_review_clusters.csv': A CSV file containing cluster IDs, top terms, and exemplars for user review.
  Users should add their assessment (I: Irrelevant, R: Relevant, B: Borderline) in the Assessment column.

NEXT STEP: Review the generated 'text_review_clusters.csv' file. Add your assessment (I, R, or B) 
for each cluster in the Assessment column. This will be used in subsequent analysis steps.

Requirements:
- Preprocessed document-term matrix and LSA components.
- Configuration file with necessary parameters.

Configuration entries:
   - 'preprocess_pickle': Path to the pickle file containing preprocessed data.
   - 'clusters_pickle': Path to the pickle file containing initial cluster data.
   - Other clustering parameters (e.g., similarity thresholds, coherence score calculations).

Created on Sun Apr 15 19:49:11 2018

@author: Felix Pichardo (original), [Your Name] (refactor)
"""

import sys
import os
import csv
import os.path as op
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity
from collections import Counter
from kneed import KneeLocator

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *

def make_centroids(cluster_names: List[int], cluster_idx: List[np.ndarray], doc_term_mat_xfm: np.ndarray) -> Dict[int, np.ndarray]:
    """
    Calculate the centroids for each cluster.

    Args:
        cluster_names (List[int]): List of cluster names/IDs.
        cluster_idx (List[np.ndarray]): List of arrays containing indices for each cluster.
        doc_term_mat_xfm (np.ndarray): Document-term matrix.

    Returns:
        Dict[int, np.ndarray]: Dictionary of cluster centroids.
    """
    return {
        name: doc_term_mat_xfm[idx, :].mean(axis=0)
        for name, idx in zip(cluster_names, cluster_idx)
    }

def calc_cluster_silhouette_score(cluster_id: int, cluster_idx_map: Dict[int, np.ndarray], 
                                  doc_term_mat_dists: np.ndarray, num_articles: int) -> float:
    """
    Average silhouette of a cluster's articles, treating the cluster vs. everything else
    as a two-group split:
        a = mean distance to the other articles in the cluster
        b = mean distance to the articles outside it
        silhouette = (b - a) / max(a, b)
    
    Same result as sklearn's silhouette_samples on that two-group labelling, but only the
    cluster's own rows of the distance matrix are used (silhouette_samples recomputed
    every article's silhouette, for every cluster).

    Args:
        cluster_id (int): The ID of the cluster.
        cluster_idx_map (Dict[int, np.ndarray]): Mapping of cluster IDs to article indices.
        doc_term_mat_dists (np.ndarray): Distance matrix between articles.
        num_articles (int): Total number of articles.

    Returns:
        float: The average silhouette score for the cluster.
    """
    members = np.asarray(cluster_idx_map[cluster_id])
    n_in = len(members)
    if n_in < 2 or n_in >= num_articles:
        return 0.0  # silhouette is 0 for a one-article cluster (and undefined if it holds everything)
    
    rows = doc_term_mat_dists[members]
    sum_in = rows[:, members].sum(axis=1)                  # diagonal is 0, so this skips the article itself
    a = sum_in / (n_in - 1)
    b = (rows.sum(axis=1) - sum_in) / (num_articles - n_in)
    denom = np.maximum(a, b)
    sil = np.divide(b - a, denom, out=np.zeros_like(a), where=denom > 0)
    return float(sil.mean())

def calc_cluster_tightness(cluster_id, cluster_idx_map: Dict, doc_term_mat_xfm: np.ndarray) -> float:
    """
    How tightly a cluster's articles sit together: the average cosine similarity between
    pairs of different articles in the cluster (0 = unrelated, 1 = identical articles;
    negative values are set to 0). Unlike similarity to the centroid, this doesn't make
    small clusters look tighter just because they're small.

    Computed from the mean vector m of the n unit-length rows: the sum of all pairwise
    similarities is n^2 * |m|^2, and the n self-similarities (each 1) are removed.

    This replaces a sum of squared distances to the centroid, which grows as a cluster gets
    looser and larger but was counted as a GOOD thing in the coherence score.

    Args:
        cluster_id: The ID of the cluster.
        cluster_idx_map (Dict): Mapping of cluster IDs to article indices.
        doc_term_mat_xfm (np.ndarray): LSA document matrix (unit-length rows).

    Returns:
        float: Tightness between 0 and 1.
    """
    cluster_rows = doc_term_mat_xfm[cluster_idx_map[cluster_id]]
    n = len(cluster_rows)
    if n < 2:
        return 0.0
    mean_sq = float(np.sum(cluster_rows.mean(axis=0) ** 2))
    mean_pairwise = (n * n * mean_sq - n) / (n * (n - 1))
    return max(mean_pairwise, 0.0)

def gaussian_dampen(x: float, mean: float, sigma: float) -> float:
    """
    Apply Gaussian dampening to a value.

    Args:
        x (float): The value to dampen.
        mean (float): The mean of the Gaussian distribution.
        sigma (float): The standard deviation of the Gaussian distribution.

    Returns:
        float: The dampened value.
    """
    from math import exp
    return exp((-1/2) * ((x - mean)/sigma)**2)

def calc_cluster_component_scores(cluster_id, cluster_sizes: Dict[int, int], 
                                  clusters_silhouette: Dict[int, float], clusters_tightness: Dict[int, float], 
                                  num_articles: int, avg_cluster_score: Dict[int, float],
                                  num_clusters: int = None) -> List[float]:
    """
    Raw (unnormalized) coherence components for one cluster:
    [size, tightness, silhouette, graph clustering coefficient]. Higher is better for each.
    num_clusters sets the 'typical' cluster size (num_articles / num_clusters); it defaults to
    the number of clusters in cluster_sizes.
    """
    num_clusters = num_clusters or len(cluster_sizes)
    cluster_size = cluster_sizes[cluster_id]
    mean_size = num_articles / num_clusters
    
    # Size component with penalty for very large clusters
    size_ratio = cluster_size / mean_size
    size_score = np.log1p(size_ratio) if size_ratio <= 1 else np.log1p(1 / size_ratio)
    
    # Tightness component (0-1)
    tightness_score = clusters_tightness[cluster_id]
    
    # Silhouette component
    silhouette_score = np.log1p(max(clusters_silhouette[cluster_id], 0))  # Ensure non-negative
    
    # Graph clustering coefficient component
    graph_coeff_score = np.log1p(avg_cluster_score[cluster_id])
    
    return [size_score, tightness_score, silhouette_score, graph_coeff_score]


def calc_coherence_scores(cluster_ids, cluster_sizes: Dict[int, int], 
                          clusters_silhouette: Dict[int, float], clusters_tightness: Dict[int, float], 
                          num_articles: int, avg_cluster_score: Dict[int, float],
                          num_clusters: int = None) -> Dict:
    """
    Coherence score for every cluster in cluster_ids.

    Each component is normalized by its maximum ACROSS clusters, then the four are averaged.
    (Previously each cluster's components were divided by that cluster's own largest
    component, so a cluster that was uniformly weak could score as high as a strong one,
    and scores weren't comparable between clusters.)
    """
    cluster_ids = list(cluster_ids)
    raw = np.array([
        calc_cluster_component_scores(cid, cluster_sizes, clusters_silhouette, clusters_tightness,
                                      num_articles, avg_cluster_score, num_clusters)
        for cid in cluster_ids
    ], dtype=float)
    
    col_max = raw.max(axis=0)
    col_max[col_max == 0] = 1  # avoid dividing by zero if a component is 0 for every cluster
    normalized = raw / col_max
    
    return {cid: float(normalized[i].mean()) for i, cid in enumerate(cluster_ids)}


def find_elbow_point(sorted_coherence_scores: List[Tuple[int, float]]) -> float:
    """
    Find the elbow point in the coherence scores.

    Args:
        sorted_coherence_scores (List[Tuple[int, float]]): List of tuples containing cluster IDs and their coherence scores.

    Returns:
        float: The elbow point (optimal coherence score threshold).
    """
    thresholds = np.linspace(
        start=max(sorted_coherence_scores, key=lambda x: x[1])[1],
        stop=min(sorted_coherence_scores, key=lambda x: x[1])[1],
        num=10
    )
    clusters_by_threshold = {
        thresh: [idx for idx, score in sorted_coherence_scores if score > thresh] 
        for thresh in thresholds
    }

    kneedle = KneeLocator(
        thresholds, 
        [len(clusters) for clusters in clusters_by_threshold.values()], 
        curve='convex', 
        direction='decreasing'
    )
    elbow_point = kneedle.elbow
    
    if elbow_point is None:
        # KneeLocator finds no elbow on flat/straight curves; use the median score instead of crashing
        elbow_point = float(np.median([score for _, score in sorted_coherence_scores]))
        print(f"No elbow found in coherence scores; using the median score ({elbow_point:.3f}) as the threshold.")
    
    plot_elbow(thresholds, clusters_by_threshold, elbow_point)
    
    return elbow_point

def plot_elbow(thresholds: np.ndarray, clusters_by_threshold: Dict[float, List[int]], elbow_point: float):
    """
    Plot the elbow curve for coherence scores.

    Args:
        thresholds (np.ndarray): Array of threshold values.
        clusters_by_threshold (Dict[float, List[int]]): Dictionary mapping thresholds to clusters.
        elbow_point (float): The calculated elbow point.
    """
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, [len(clusters) for clusters in clusters_by_threshold.values()], 'b-', marker='o')
    plt.xlabel('Coherence Score Threshold')
    plt.ylabel('Number of Clusters')
    plt.title('Number of Clusters by Coherence Score Threshold')
    plt.axvline(x=elbow_point, color='r', linestyle='--')
    plt.show()

def merge_clusters(similarity_matrix: np.ndarray, threshold: float, centroids: Dict[int, np.ndarray]) -> Dict[str, np.ndarray]:
    merged_centroids = {}
    merged = set()
    centroid_keys = list(centroids.keys())
    
    # Create a list of all possible merge pairs with their similarity scores
    merge_candidates = []
    for i, cluster_i_key in enumerate(centroid_keys):
        for j, cluster_j_key in enumerate(centroid_keys[i+1:], start=i+1):
            if similarity_matrix[i, j] >= threshold:
                merge_candidates.append((cluster_i_key, cluster_j_key, similarity_matrix[i, j]))
    
    # Sort merge candidates by similarity score in descending order
    merge_candidates.sort(key=lambda x: x[2], reverse=True)
    
    # Perform merging
    for cluster_i_key, cluster_j_key, _ in merge_candidates:
        if cluster_i_key not in merged and cluster_j_key not in merged:
            new_centroid = (centroids[cluster_i_key] + centroids[cluster_j_key]) / 2
            new_cluster_id = f"merged_{cluster_i_key}_{cluster_j_key}"
            merged_centroids[new_cluster_id] = new_centroid
            merged.update([cluster_i_key, cluster_j_key])
    
    return merged_centroids

def update_cluster_info(clusters_info: Dict[int, Dict], merged_centroids: Dict[str, np.ndarray]) -> Dict[str, Dict]:
    """
    Update clusters_info with merged clusters.

    Args:
        clusters_info (Dict[int, Dict]): Original cluster information.
        merged_centroids (Dict[str, np.ndarray]): Merged cluster centroids.

    Returns:
        Dict[str, Dict]: Updated cluster information including merged clusters.
    """
    updated_info = {}
    for new_cluster_id, centroid in merged_centroids.items():
        cluster_ids_to_merge = map(int, new_cluster_id.split('_')[1:])
        info_to_merge = [clusters_info[cluster_id] for cluster_id in cluster_ids_to_merge]
        merged_info = {
            "centroids": centroid,
            "titles": np.hstack([info["titles"] for info in info_to_merge]),
            "indices": np.hstack([info["indices"] for info in info_to_merge])
        }
        updated_info[new_cluster_id] = merged_info
    return updated_info

def aggregate_avg_cluster_score(merged_clusters_info: Dict[str, Dict], avg_cluster_score: Dict[int, float]) -> Dict[str, float]:
    """
    Aggregate the average cluster score for merged clusters.

    Args:
        merged_clusters_info (Dict[str, Dict]): Information about merged clusters.
        avg_cluster_score (Dict[int, float]): Original average cluster scores.

    Returns:
        Dict[str, float]: Aggregated average cluster scores including merged clusters.
    """
    aggregated_scores = {}
    for merged_id, info in merged_clusters_info.items():
        if isinstance(merged_id, str) and '_' in merged_id:
            original_ids = [int(id) for id in merged_id.split('_')[1:]]
            aggregated_scores[merged_id] = np.mean([avg_cluster_score[orig_id] for orig_id in original_ids])
        else:
            aggregated_scores[merged_id] = avg_cluster_score[merged_id]
    return aggregated_scores

def get_cluster_top_terms(cluster_id, cluster_centroids, latent_sa, terms, num_terms=20):
    cluster_centroid = cluster_centroids[cluster_id]
    # Signed weights: the largest POSITIVE ones are the terms the cluster is about. (np.abs() used to
    # also list terms the cluster is strongly missing.)
    cluster_term_weights = np.dot(cluster_centroid, latent_sa.components_)
    sorted_terms_idx = np.argsort(cluster_term_weights)[::-1][:num_terms]
    top_terms = [terms[idx] for idx in sorted_terms_idx]
    
    cnt_sub_in_terms = lambda x: sum([1 for term in top_terms if x in term])
    cleaned_top_terms = [term for term in top_terms if cnt_sub_in_terms(term) == 1]
    
    return cleaned_top_terms


def save_cluster_info(group_idx, centroids_infreq_top_terms, sample_titles, cluster_exemplars):
    df_cols = ['cluster', 'terms', 'titles', 'exemplar', 'order']
    df_data = [
        group_idx,
        [centroids_infreq_top_terms[idx] for idx in group_idx],
        [sample_titles[idx] for idx in group_idx],
        [cluster_exemplars[idx] for idx in group_idx],
        list(range(len(group_idx)))
    ]
    df_dict = dict(zip(df_cols, df_data))
    cluster_df = pd.DataFrame.from_dict(df_dict)
    cluster_csv = op.join('data', 'cluster_info.txt')
    cluster_df.to_csv(cluster_csv, sep='\t', encoding='utf-8', index=False)


def save_clustered_sample(sample_titles, data):
    sample_cols = ['group', 'title', 'abstract', 'data_row']
    sample_group = []
    sample_title = []
    sample_abstract = []
    sample_article_idx = []
    # title -> first row with that title (built once, instead of scanning every row per title)
    first_row_of_title = {}
    for row_idx, title in zip(data.index, data.title):
        first_row_of_title.setdefault(title, row_idx)
    for key, titles in sample_titles.items():
        sample_group.extend([str(key)] * len(titles))
        sample_title.extend(titles)
        data_idx = [first_row_of_title[title] for title in titles]
        sample_abstract.extend(data.loc[data_idx].abstract)
        sample_article_idx.extend(data_idx)

    sample_data = [sample_group, sample_title, sample_abstract, sample_article_idx]
    sample_dict = dict(zip(sample_cols, sample_data))
    sample_df = pd.DataFrame.from_dict(sample_dict)
    sample_df.to_csv(op.join('data', 'clustered_sample.txt'), sep='\t', encoding='utf-8', index=False)


def save_cluster_details(group_idx, centroids_infreq_top_terms, cluster_exemplars, cluster_most_relevant, sample_titles):
    # Own file name: this used to write to clustered_sample.txt and overwrite save_clustered_sample's output
    with open(op.join('data', 'cluster_details.txt'), 'w', encoding='utf-8') as f:
        for order, cluster in enumerate(group_idx):
            f.write(f'Cluster {cluster}, Coherence Rank {order+1}:\n')
            f.write('Terms: ')
            f.write(', '.join(centroids_infreq_top_terms[cluster]))
            f.write('\n')

            f.write(f'Exemplar: *{cluster_exemplars[cluster]}*\n')
            f.write(f'Most relevant: *{cluster_most_relevant[cluster]}*\n')

            f.write('Articles:\n')
            for title in sample_titles[cluster]:
                if title not in [cluster_exemplars[cluster], cluster_most_relevant[cluster]]:
                    f.write(f'-{title[:145]}\n')
            f.write('\n')


def pickle_cluster_data(group_centroids, final_clusters_info, final_cluster_doc_term_mat_rows, 
                        final_cluster_names, final_cluster_titles, final_coherence_scores):
    cluster_pickle = op.join('data', 'cluster_abstracts.pickle')
    with open(cluster_pickle, 'wb') as p:
        pickle.dump([
            group_centroids, final_clusters_info, final_cluster_doc_term_mat_rows,
            final_cluster_names, final_cluster_titles, final_coherence_scores
        ], p)


def output_clusters_for_review(config: Dict, final_cluster_names: List, centroids_infreq_top_terms: Dict, cluster_exemplars: Dict, final_coherence_scores : Dict,
                               final_cluster_titles: Dict, sample_titles: Dict, peripheral_titles: Dict = None,
                               criteria_names: List = None, criteria_coverage: Dict = None,
                               num_sample_titles: int = 5):
    """
    Output the list of clusters as a CSV file for user review.
    
    Args:
    config (Dict): User configuration dictionary
    final_cluster_names (List): List of final cluster names/IDs
    centroids_infreq_top_terms (Dict): Dictionary of infrequent top terms for each cluster
    cluster_exemplars (Dict): Dictionary of exemplar articles for each cluster
    final_coherence_scores (Dict): Dictionary of coherence scores for each cluster
    final_cluster_titles (Dict): All titles in each cluster (for the size)
    sample_titles (Dict): Representative (central) titles for each cluster
    peripheral_titles (Dict): The least typical titles of each cluster
    criteria_names (List): Names of the inclusion criteria (AND-blocks of the search query)
    criteria_coverage (Dict): For each cluster, the share of its articles matching each criterion
    num_sample_titles (int): How many sample titles to show besides the exemplar
    
    The function creates a CSV file with columns:
    cluster_id, Size, Top Terms, Exemplar, Sample Titles, Peripheral Titles, Coherence,
    one column per criterion (C1 (...), C2 (...), ...), user_judgment, fails
    
    user_judgment is left blank for the user to fill in with I, R, or B
    (Irrelevant, Relevant, or Borderline). fails is optional: the numbers of the criteria an
    I or B cluster fails (e.g. '3' or '1, 3').
    """
    criteria_names = criteria_names or []
    criteria_coverage = criteria_coverage or {}
    output_file = config.get('text_review_clusters_csv', 'data/text_review_clusters.csv')
    
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['cluster_id', 'Size', 'Top Terms', 'Exemplar', 'Sample Titles', 'Peripheral Titles',
                         'Coherence'] + list(criteria_names) + ['user_judgment', 'fails'])
        
        for cluster_id in final_cluster_names:
            size = len(final_cluster_titles.get(cluster_id, []))
            top_terms = ', '.join(centroids_infreq_top_terms.get(cluster_id, ['N/A']))
            exemplar = cluster_exemplars.get(cluster_id, 'N/A')
            samples = [t for t in sample_titles.get(cluster_id, []) if t != exemplar][:num_sample_titles]
            if not samples:
                # Very small clusters have no sample: show their articles
                samples = list(final_cluster_titles.get(cluster_id, []))[:num_sample_titles]
            peripheral = (peripheral_titles or {}).get(cluster_id, [])
            coherence = np.round(final_coherence_scores.get(cluster_id, 'N/A'), 2)
            coverage = [f"{share:.0%}" for share in criteria_coverage.get(cluster_id, [])]
            coverage += [''] * (len(criteria_names) - len(coverage))
            writer.writerow([cluster_id, size, top_terms, exemplar, ' | '.join(samples),
                             ' | '.join(peripheral), coherence] + coverage + ['', ''])
    
    print(f"Cluster review file created: {output_file}")
    print("Please open this file and add your assessment (I, R, or B) in the user_judgment column for each cluster.")
    if criteria_names:
        print("The C1, C2, ... columns show the share of each cluster's articles that match each part (AND-block) of "
              "your search query. For I or B clusters, you can list the criteria they fail in the 'fails' column "
              "(e.g. '3' or '1, 3'); step 04 learns each criterion from these.")

def relative_gap_threshold(sorted_coherence_scores, gap_threshold=0.5):
    scores = [score for _, score in sorted_coherence_scores]
    gaps = [(scores[i] - scores[i+1]) / scores[i] for i in range(len(scores)-1)]
    if not gaps:
        return [sorted_coherence_scores[0][0]]
    cut_point = next((i for i, gap in enumerate(gaps) if gap > gap_threshold), len(sorted_coherence_scores)-1)
    return [idx for idx, _ in sorted_coherence_scores[:cut_point+1]]


# Load configuration and data
config = load_user_config()
data = load_data(config, clustered_data=True)
data.reset_index(drop=True, inplace=True)

# Get the configuration parameters
preprocess_pickle_filename = normalize_path(config.get('preprocess_pickle', './data/text_analysis/large_files/preprocessed_abstracts.pickle'))
clusters_pickle_filename = normalize_path(config.get('clusters_pickle', './data/text_analysis/large_files/clusters.pickle'))

# Load preprocessed abstract data
latent_sa, doc_term_mat_xfm, terms = load_from_pickle(preprocess_pickle_filename)
clusters, avg_cluster_score, G_strong = load_from_pickle(clusters_pickle_filename)
if doc_term_mat_xfm.shape[0] != data.shape[0]:
    raise ValueError(f"The step 01 output has {doc_term_mat_xfm.shape[0]} articles but the clustered data has "
                     f"{data.shape[0]}. The data changed since step 01 ran: rerun steps 01 and 02.")

# Data validation
validate_data(data, required_columns=['title', 'abstract', 'cluster'])

# Prepare cluster data (row indices and titles of each cluster, gathered in one pass)
data.cluster = data.cluster.astype(int)
cluster_names = [cluster for cluster in data.cluster.unique() if cluster != 999]
rows_by_cluster = data.groupby('cluster').indices          # cluster -> array of row positions
cluster_idx_map = {name: rows_by_cluster[name] for name in cluster_names}
cluster_idx_list = [cluster_idx_map[name] for name in cluster_names]
cluster_titles = {name: data.title.values[cluster_idx_map[name]] for name in cluster_names}
cluster_sizes = {name: len(titles) for name, titles in cluster_titles.items()}

assert all(size > 0 for size in cluster_sizes.values()), "Found clusters with zero size"

# Calculate centroids and distances
centroids = make_centroids(cluster_names, cluster_idx_list, doc_term_mat_xfm)
doc_term_mat_dists = cosine_distances(doc_term_mat_xfm)
doc_term_mat_dists = np.clip(doc_term_mat_dists, 0, None)  # remove tiny negative float error
np.fill_diagonal(doc_term_mat_dists, 0)                     # 'precomputed' silhouette requires an exact-zero diagonal

# Calculate silhouette scores and tightness
clusters_silhouette = {
    key: calc_cluster_silhouette_score(key, cluster_idx_map, doc_term_mat_dists, data.shape[0])
    for key in cluster_names
}

clusters_tightness = {
    key: calc_cluster_tightness(key, cluster_idx_map, doc_term_mat_xfm)
    for key in cluster_names
}

# Calculate coherence scores
clusters_coherence_score = calc_coherence_scores(
    cluster_names, cluster_sizes, clusters_silhouette, clusters_tightness,
    data.shape[0], avg_cluster_score
)

sorted_coherence_scores = sorted(clusters_coherence_score.items(), key=lambda x: x[1], reverse=True)

# Prepare clusters info
clusters_info = {
    cluster_id: {
        "centroids": centroids[cluster_id],
        "titles": cluster_titles[cluster_id],
        "indices": cluster_idx_map[cluster_id],
    }
    for cluster_id, _ in sorted_coherence_scores
}

# Find elbow point and threshold clusters
if (len(sorted_coherence_scores) > 5) or (data.shape[0] > 100):
    score_thresh = find_elbow_point(sorted_coherence_scores)
    thresholded_idx = [idx for idx, score in sorted_coherence_scores if score > score_thresh]
else:
    thresholded_idx = relative_gap_threshold(sorted_coherence_scores)

filtered_sorted_coherence_scores = {idx: score for idx, score in sorted_coherence_scores if idx not in thresholded_idx}

# Start of potential merging process
print("Checking for potential cluster merging...")

if len(filtered_sorted_coherence_scores) > 1:
    # Calculate similarity threshold and matrix
    centroid_dict = {cluster_id: centroids[cluster_id] for cluster_id in filtered_sorted_coherence_scores.keys()}
    centroid_list = list(centroid_dict.values())
    similarity_matrix = cosine_similarity(centroid_list)
    similarity_matrix_flat = np.round(similarity_matrix[np.tril_indices_from(similarity_matrix)], 7)
    similarity_threshold = np.percentile(similarity_matrix_flat[similarity_matrix_flat < 1], 90)

    # Merge clusters
    merged_centroids = merge_clusters(similarity_matrix, similarity_threshold, centroid_dict)
else:
    merged_centroids = {}

if merged_centroids:
    print(f"Candidate merges: {len(merged_centroids)}")
    merged_clusters_info = update_cluster_info(clusters_info, merged_centroids)
    
    # A merged cluster's centroid is the mean of ALL its articles. (It was the average of the
    # two centroids, which over-weights the smaller cluster.)
    for info in merged_clusters_info.values():
        info['centroids'] = doc_term_mat_xfm[info['indices']].mean(axis=0)
    merged_idx_map = {cid: info['indices'] for cid, info in merged_clusters_info.items()}
    
    # Score the original clusters and the merge candidates TOGETHER, so every score is on the
    # same scale. (Merged clusters used to be scored only against each other, with their sizes
    # doubled, so their coherence couldn't be compared with the originals' on the review sheet.)
    num_articles = data.shape[0]
    all_idx_map = {**cluster_idx_map, **merged_idx_map}
    all_sizes = {cid: len(idx) for cid, idx in all_idx_map.items()}
    all_silhouette = {**clusters_silhouette, **{
        cid: calc_cluster_silhouette_score(cid, merged_idx_map, doc_term_mat_dists, num_articles)
        for cid in merged_idx_map}}
    all_tightness = {**clusters_tightness, **{
        cid: calc_cluster_tightness(cid, merged_idx_map, doc_term_mat_xfm)
        for cid in merged_idx_map}}
    all_avg_cluster_score = {**avg_cluster_score, **aggregate_avg_cluster_score(merged_clusters_info, avg_cluster_score)}
    joint_scores = calc_coherence_scores(all_idx_map.keys(), all_sizes, all_silhouette, all_tightness,
                                         num_articles, all_avg_cluster_score, num_clusters=len(cluster_names))
    
    # Keep a merged cluster if it is at least as coherent as the weakest original cluster that passed
    bar = min((joint_scores[cid] for cid in thresholded_idx), default=-np.inf)
    kept_merged = [cid for cid in merged_idx_map if joint_scores[cid] >= bar]
    print(f"{len(kept_merged)} of {len(merged_idx_map)} merged clusters are at least as coherent "
          "as the weakest original cluster that passed; keeping those.")
    
    final_cluster_ids = list(thresholded_idx) + kept_merged
    final_score_source = joint_scores
else:
    print("No clusters were merged. Keeping only original high-scoring clusters.")
    merged_clusters_info = {}
    final_cluster_ids = list(thresholded_idx)
    final_score_source = clusters_coherence_score

# Gather everything for the final clusters (originals and kept merges alike)
all_clusters_info = {**clusters_info, **merged_clusters_info}
final_centroids = {cid: all_clusters_info[cid]['centroids'] for cid in final_cluster_ids}
final_clusters_info = {cid: all_clusters_info[cid] for cid in final_cluster_ids}
final_cluster_doc_term_mat_rows = {cid: doc_term_mat_xfm[all_clusters_info[cid]['indices'], :] for cid in final_cluster_ids}
final_cluster_titles = {cid: all_clusters_info[cid]['titles'] for cid in final_cluster_ids}
final_coherence_scores = sorted(((cid, final_score_source[cid]) for cid in final_cluster_ids),
                                key=lambda x: x[1], reverse=True)
final_cluster_names = [cid for cid, _ in final_coherence_scores]

print("Merging process completed.")

# How much of the corpus the review sheet covers (the rest is predicted by the classifiers in step 04)
n_total = data.shape[0]
n_covered = sum(len(final_cluster_titles[cid]) for cid in final_cluster_ids)
n_solo = int((data.cluster == 999).sum())
print(f"Review sheet: {len(final_cluster_ids)} clusters covering {n_covered} of {n_total} articles "
      f"({n_covered / n_total:.0%}). {n_solo} articles are solo and {n_total - n_covered - n_solo} are in "
      "clusters not shown; those articles get predictions from the classifiers, not from your review.")

# Inclusion criteria (AND-blocks of the search query): share of each cluster's articles matching each
criteria = load_criteria(config)
criteria_names = [name for name, _ in criteria]
criteria_coverage = {}
if criteria:
    crit_match = criteria_matches(data, criteria)
    criteria_coverage = {cid: crit_match[all_clusters_info[cid]['indices']].mean(axis=0) for cid in final_cluster_ids}

# Calculate infrequent top terms
print("Calculating infrequent top terms for clusters...")
centroids_top_terms = {}
all_infreq_top_centroid_terms = Counter()
for cluster_id in final_centroids.keys():
    top_terms = get_cluster_top_terms(cluster_id, final_centroids, latent_sa, terms)[:50]
    centroids_top_terms[cluster_id] = top_terms
    all_infreq_top_centroid_terms.update(top_terms)

max_cnt = max(all_infreq_top_centroid_terms.values())
max_freq = max_cnt // 2 if max_cnt > 7 else max_cnt

# Drop terms that are top terms of many clusters (they don't tell clusters apart)
centroids_infreq_top_terms = {
    cluster_id: [term for term in top_terms if all_infreq_top_centroid_terms[term] < max_freq][:20]
    for cluster_id, top_terms in centroids_top_terms.items()
}

# Check for infrequent terms
print("Checking for infrequent terms in clusters...")

if sum([results != [] for _, results in centroids_infreq_top_terms.items()]) == 0:
    # if all infrequent terms are empty, use the original top terms
    centroids_infreq_top_terms = centroids_top_terms
else:
    # if some infrequent terms are present, use them
    print("Some infrequent terms found. Using them for clusters.")
    for cluster_id in final_centroids.keys():
        if centroids_infreq_top_terms[cluster_id] == []:
            centroids_infreq_top_terms[cluster_id] = centroids_top_terms[cluster_id]

# Prepare final data
print("Preparing final data...")
group_centroids = {key: final_centroids[key] for key, _ in final_coherence_scores}

cmp_arts_centroid = lambda x: np.dot(final_cluster_doc_term_mat_rows[x], group_centroids[x])
art_dot_centroid = {idx: cmp_arts_centroid(idx) for idx in group_centroids.keys()}

get_top_art_idx = lambda x: np.unique(np.concatenate([
    np.where((art_dot_centroid[x] >= 0.9))[0],
    np.where(art_dot_centroid[x] > np.round(np.median(art_dot_centroid[x]), 5))[0]
]))

idx_top_arts = {idx: get_top_art_idx(idx).tolist() for idx in group_centroids.keys()}
sorted_dot_centroids = {key: np.sort(dot.copy()) for key, dot in art_dot_centroid.items()}

# Resample data: drop clusters with a single top article, then trim the large ones
group_idx = list(idx_top_arts.keys())
while True:
    group_lens = [len(idx_top_arts[idx]) for idx in group_idx]
    if 1 not in group_lens:
        break
    idx_to_remove = [idx for idx in group_idx if len(idx_top_arts[idx]) == 1]
    for idx in idx_to_remove:
        group_idx.remove(idx)

resample_len = 2 * min(group_lens)
to_resample = [idx for idx in group_idx if len(idx_top_arts[idx]) > resample_len]

resampled_idx = idx_top_arts.copy()
for group in to_resample:
    vals_to_find = sorted_dot_centroids[group][-resample_len:]
    new_idx = []
    for val in vals_to_find:
        new_idx.extend(np.where(art_dot_centroid[group] == val)[0].tolist())
    resampled_idx[group] = list(set(new_idx))

# Most central articles first (they used to come out in file order)
for cluster in resampled_idx:
    resampled_idx[cluster] = sorted(resampled_idx[cluster], key=lambda i: -art_dot_centroid[cluster][i])

sample_titles = {
    cluster: [final_cluster_titles[cluster][i] for i in resampled_idx[cluster]] 
    for cluster in resampled_idx.keys()
}
# Get exemplars and most relevant articles
get_exemplar_idx = lambda x: np.where(art_dot_centroid[x] == art_dot_centroid[x].max())
cluster_exemplars = {
    cluster: final_cluster_titles[cluster][get_exemplar_idx(cluster)[0][0]] 
    for cluster in group_idx
}

# Least typical members (farthest from the centroid). The review sheet shows these too, so an
# impure cluster doesn't look clean just because its most central articles are.
peripheral_titles = {}
for cluster in final_cluster_ids:
    n_members = len(final_cluster_titles[cluster])
    farthest = np.argsort(art_dot_centroid[cluster])[:min(2, n_members // 4)]
    peripheral_titles[cluster] = [final_cluster_titles[cluster][i] for i in farthest]

avg_centroid = doc_term_mat_xfm.mean(axis=0)
# Each article's similarity to the corpus-average vector. (This used to multiply the rows by a single
# number, so 'most relevant' was the article with the largest single coordinate.)
cluster_cmp_avg = {cid: final_cluster_doc_term_mat_rows[cid] @ avg_centroid for cid in group_centroids.keys()}

get_relevant_idx = lambda x: np.where(cluster_cmp_avg[x] == cluster_cmp_avg[x].max())
cluster_most_relevant = {
    cluster: final_cluster_titles[cluster][get_relevant_idx(cluster)[0][0]]
    for cluster in cluster_cmp_avg.keys()
}

# Save results
print("Saving results...")
save_cluster_info(group_idx, centroids_infreq_top_terms, sample_titles, cluster_exemplars)
save_clustered_sample(sample_titles, data)
save_cluster_details(group_idx, centroids_infreq_top_terms, cluster_exemplars, cluster_most_relevant, sample_titles)

# Pickle other variables
print("Pickling final data...")
pickle_cluster_data(group_centroids, final_clusters_info, final_cluster_doc_term_mat_rows, 
                    final_cluster_names, final_cluster_titles, final_coherence_scores)

print("Clustering process completed.")

# After all cluster processing is complete
output_clusters_for_review(config, final_cluster_names, centroids_infreq_top_terms, cluster_exemplars, dict(final_coherence_scores),
                           final_cluster_titles, sample_titles, peripheral_titles, criteria_names, criteria_coverage)
