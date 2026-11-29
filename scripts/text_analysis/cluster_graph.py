# -*- coding: utf-8 -*-
"""
STEP 02: Cluster Graph

This script groups articles into clusters using an ensemble of clustering runs on the LSA
vectors from step 01, then links articles that are consistently grouped together.

The script outputs two pickle files:
1. The co-assignment distance matrix (edist)
2. The clusters, their average clustering scores, and the network graph

And two text files:
1. The titles of articles in each cluster
2. The dataset with a 'cluster' column added

Description of Method:
1. **Preprocessing**: Step 01 vectorizes the text with Latent Semantic Analysis (LSA).
2. **Number of clusters (k)**: Several k-selection methods (BIC, smoothed silhouette elbow,
   agreement between methods) are combined to pick a base k.
3. **Ensemble**: Many clustering runs (k-means, DBSCAN, agglomerative), each on a random
   subset of features with a little noise added, and each with its own number of clusters
   (0.5x to 2x the base k), so the result reflects structure at several scales. Runs where (almost) everything lands in one
   cluster, or (almost) everything is DBSCAN noise, carry no information and are skipped.
   **Citation view**: if final_qc_preproc.py collected reference lists, some extra runs cluster
   the articles by what they cite (shared references and direct citations). citation_weight
   (default 0.3) is the share of runs that use citations. Articles without citation data sit
   those runs out instead of counting as unlike everyone.
4. **Co-assignment distance**: For each pair of articles, the fraction of the runs they both
   took part in that put them in DIFFERENT clusters (0 = always together, 1 = never together).
5. **Clusters**: average-linkage clustering of the co-assignment distances (evidence
   accumulation clustering, Fred & Jain 2005). Groups merge only while their members were, on
   average, clustered together often enough, so one bridging article can't fuse two topics. The
   cut is the most stable one (the number of groups that survives the widest range of distance
   thresholds) among cut_k_range (default 1.5x to 3x the base k) groups. This replaces connected
   components with a tuned threshold, which in testing left about half the articles solo.
6. **Solos**: groups of one article are 'solo' (cluster 999); solos close to a cluster centroid
   are reassigned.
7. **Output**: Clusters are sorted by size and their titles written to a text file.

Created on Sat Apr 14 15:19:05 2018

@author: Felix Pichardo
"""

import sys
import os
import os.path as op

# Add the 'scripts' subdirectory to the Python path
# This imports utility and basic modules functions from the 'scripts' directory
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *

# Script specific imports
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import distance
from scipy.interpolate import UnivariateSpline
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.metrics.cluster import silhouette_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from kneed import KneeLocator



def compute_bic(kmeans, X):
    """
    Computes the Bayesian Information Criterion (BIC) metric for a given set of clusters.

    Args:
        kmeans (list): List of clustering objects from scikit-learn.
        X (ndarray): Multidimensional numpy array of data points.

    Returns:
        float: The BIC value. Higher values indicate better clustering.
    """
    
    # assign centers and labels
    centers = [kmeans.cluster_centers_]
    labels = kmeans.labels_
    
    # number of clusters
    m = kmeans.n_clusters
    
    # size of the clusters
    n = np.bincount(labels)
    
    # size of data set
    N, d = X.shape

    # compute variance for all clusters beforehand
    cl_var = (1.0 / (N - m) / d) * sum([sum(distance.cdist(X[np.where(labels == i)], [centers[0][i]],
             'euclidean')**2) for i in range(m)])

    const_term = 0.5 * m * np.log(N) * (d + 1)

    BIC = np.sum([n[i] * np.log(n[i]) -
                  n[i] * np.log(N) -
                  ((n[i] * d) / 2) * np.log(2 * np.pi * cl_var) -
                  ((n[i] - 1) * d / 2) for i in range(m)]) - const_term

    return BIC


def kmeans_test_grouping(data_vector, ncluster_max, ncluster_min, kmeans_init='random', n_init=10, sim='bic'):
    """
    Performs k-means clustering on the given data vector and returns the optimal number of clusters based on the specified similarity measure.

    Args:
        data_vector (array-like): The input data vector to be clustered.
        ncluster_max (int): The maximum number of clusters to consider.
        ncluster_min (int): The minimum number of clusters to consider.
        kmeans_init (str, optional): The method to initialize the centroids. Defaults to 'random'.
        n_init (int, optional): The number of times the k-means algorithm will be run with different centroid seeds. Defaults to 10.
        sim (str, optional): The similarity measure to determine the optimal number of clusters. Can be 'bic' (Bayesian Information Criterion), 'sil' (Silhouette Score), or 'cal' (Calinski-Harabasz Score). Defaults to 'bic'.

    Returns:
        tuple: A tuple containing two lists - ns and scores. 
            - ns (list): The list of number of clusters considered.
            - scores (list): The list of similarity scores corresponding to each number of clusters.
    """
    
    scores = []
    ns = []
    for k in range(ncluster_min, ncluster_max, 5):
        clf = KMeans(k, init=kmeans_init, n_init=n_init).fit(data_vector)

        if sim.lower() == 'bic':
            scores.append(compute_bic(clf, data_vector))
        elif sim.lower() == 'sil':
            scores.append(silhouette_score(data_vector, clf.labels_))
        elif sim.lower() == 'cal':
            scores.append(calinski_harabasz_score(data_vector, clf.labels_))
        else:
            raise ValueError("Invalid similarity measure. Please choose one of 'bic', 'sil', or 'cal'.")
        ns.append(k)

    return ns, scores


def test_groups(data_vector, iterations=10, max_k=30, min_k=2, kmeans_init='random', n_init=10, sim='bic'):
    """
    Test different groupings using k-means clustering algorithm.

    Args:
        data_vector (list): The data vector to be clustered.
        iterations (int, optional): The number of times to run the clustering algorithm. Defaults to 10.
        max_k (int, optional): The maximum number of clusters to test. Defaults to 30.
        min_k (int, optional): The minimum number of clusters to test. Defaults to 2.
        kmeans_init (str, optional): The method to initialize the k-means algorithm. Defaults to 'random'.
        n_init (int, optional): k-means restarts per fit. Defaults to 10 (the `iterations`
            repeats already average over random starts, so more restarts mostly cost time).
        sim (str, optional): The similarity measure to use for selecting the best number of clusters. Defaults to 'bic'.

    Returns:
        list: A list of the best number of clusters for each run of the clustering algorithm.
    """
    
    best_ns = []
    for i in range(iterations):
        ns, scores = kmeans_test_grouping(data_vector, max_k, min_k,
                                          kmeans_init=kmeans_init, n_init=n_init, sim=sim)
        best_ns.append(ns[scores.index(max(scores))])

    return best_ns


def determine_best_k_adaptive(doc_term_mat_xfm, group_iterations, kmeans_init, kmeans_sim):
    n_samples = doc_term_mat_xfm.shape[0]
    min_k = max(2, int(np.sqrt(n_samples) / 2))
    max_k = min(int(np.sqrt(n_samples) * 2), n_samples // 2)
    
    best_ns = np.array(test_groups(doc_term_mat_xfm, iterations=group_iterations, 
                                   min_k=min_k, max_k=max_k, 
                                   kmeans_init=kmeans_init, sim=kmeans_sim))
    median_k = np.ceil(int(np.median(best_ns)))
    
    if median_k <= 3:
        return np.ceil(int(np.mean(best_ns)))
    else:
        return median_k

def determine_best_k_smooth_elbow(doc_term_mat_xfm, kmeans_init, min_k=2, max_k=20):
    n_samples = doc_term_mat_xfm.shape[0]
    max_k = min(max_k, n_samples // 2)
    k_range = range(min_k, max_k + 1)
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, init=kmeans_init, n_init=10).fit(doc_term_mat_xfm)
        score = silhouette_score(doc_term_mat_xfm, kmeans.labels_)
        silhouette_scores.append(score)

    x = np.array(k_range)
    y = np.array(silhouette_scores)
    
    if len(x) < 4:
        return int(x[np.argmax(y)])  # too few points to smooth

    # Smoothing factor relative to how much the silhouette actually varies. (A fixed s=0.5 was
    # far larger than the variation in silhouette values, so the 'spline' was just a cubic fit.)
    spline = UnivariateSpline(x, y, s=0.1 * np.sum((y - y.mean()) ** 2))
    x_smooth = np.linspace(x.min(), x.max(), 100)
    y_smooth = spline(x_smooth)

    kneedle = KneeLocator(x_smooth, y_smooth, S=1.0, curve='concave', direction='increasing')
    if kneedle.elbow is None:
        # No elbow (e.g. silhouette only falls as k grows): use the k with the best silhouette.
        # (round(None) used to crash here.)
        return int(x[np.argmax(y)])
    
    return round(kneedle.elbow)

def determine_best_k_consensus(doc_term_mat_xfm, kmeans_init):
    n_samples = doc_term_mat_xfm.shape[0]
    max_k = min(20, n_samples // 2)
    k_range = range(2, max_k + 1)
    consensus_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, init=kmeans_init, n_init=10).fit(doc_term_mat_xfm)
        agg_ward = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(doc_term_mat_xfm)
        agg_complete = AgglomerativeClustering(n_clusters=k, linkage='complete').fit(doc_term_mat_xfm)

        score = np.median([
            adjusted_rand_score(kmeans.labels_, agg_ward.labels_),
            adjusted_rand_score(kmeans.labels_, agg_complete.labels_),
            adjusted_rand_score(agg_ward.labels_, agg_complete.labels_)
        ])

        consensus_scores.append(score)

    best_k = k_range[np.argmax(consensus_scores)]
    return best_k

def sample_best_k_smooth_elbow(doc_term_mat_xfm, kmeans_init='k-means++', n_samples=10, min_k=2, max_k=20):
    best_k_samples = []
    
    for _ in range(n_samples):
        best_k = determine_best_k_smooth_elbow(doc_term_mat_xfm, kmeans_init, min_k, max_k)
        best_k_samples.append(best_k)
    
    median_best_k = np.ceil(int(np.median(best_k_samples)))
    
    if median_best_k <= 3:
        return np.ceil(int(np.mean(best_k_samples)))
    else:
        return median_best_k

def determine_best_k_master(doc_term_mat_xfm, group_iterations, kmeans_init, kmeans_sim):
    n_samples = doc_term_mat_xfm.shape[0]
    
    # Thresholds for different methods
    LARGE_THRESHOLD = 1000000  # Adjust as needed
    MEDIUM_THRESHOLD = 10000  # Adjust as needed
    
    if n_samples >= LARGE_THRESHOLD:
        print("Large dataset detected. Using adaptive method.")
        return determine_best_k_adaptive(doc_term_mat_xfm, group_iterations, kmeans_init, kmeans_sim)
    
    elif n_samples >= MEDIUM_THRESHOLD:
        print("Medium dataset detected. Using multiple runs of smooth elbow method.")
        return sample_best_k_smooth_elbow(doc_term_mat_xfm, kmeans_init, n_samples=20)
    
    else:
        print("Small dataset detected. Using combination of methods.")
        adaptive_k = determine_best_k_adaptive(doc_term_mat_xfm, group_iterations, kmeans_init, kmeans_sim)
        smooth_elbow_k = determine_best_k_smooth_elbow(doc_term_mat_xfm, kmeans_init)
        consensus_k = determine_best_k_consensus(doc_term_mat_xfm, kmeans_init)
        
        best_k = int(np.ceil(np.median([adaptive_k, smooth_elbow_k, consensus_k])))
        
        if best_k <= 3:
            best_k =  int(np.ceil(np.mean([adaptive_k, smooth_elbow_k, consensus_k])))
        
        print(f"Results: Adaptive={adaptive_k}, Smooth Elbow={smooth_elbow_k}, Consensus={consensus_k}")
        print(f"Final best k: {best_k}")
        
        return best_k


def is_degenerate(labels, max_share=0.9):
    """
    True if a clustering run carries (almost) no information: at least `max_share` of the
    articles are DBSCAN noise (-1), or a single cluster holds at least `max_share` of them.
    """
    if np.mean(labels == -1) >= max_share:
        return True
    clustered = labels[labels >= 0]
    return clustered.size > 0 and np.bincount(clustered).max() >= max_share * len(labels)


def noise_as_singletons(labels):
    """
    Give every DBSCAN noise point (-1) its own label.
    (Previously all noise points shared one label, so articles DBSCAN couldn't place
    counted as 'grouped together' with each other in every run.)
    """
    labels = labels.copy()
    noise = labels == -1
    labels[noise] = labels.max() + 1 + np.arange(noise.sum())
    return labels


def estimate_dbscan_eps(X, min_samples):
    """
    Median distance from each article to its `min_samples`-th nearest neighbour: with this eps,
    roughly half the articles are DBSCAN core points.
    (Previously the median distance to the NEAREST neighbour, computed once on the full
    feature set and shrunk by 0.7. Runs use 65% of the features, so distances are smaller
    there, but the nearest-neighbour eps was so small that most runs were all noise.)
    """
    distances, _ = NearestNeighbors(n_neighbors=min_samples + 1).fit(X).kneighbors(X)
    return np.median(distances[:, min_samples])  # column 0 is the article itself


def group_abstracts_ensemble(doc_term_mat_xfm, best_k, num_groupings, kmeans_init, k_n_init):
    """
    Run `num_groupings` rounds of k-means, DBSCAN and agglomerative clustering, each round on
    a random 65% of the LSA features plus a little noise. Each round picks its own number of
    clusters between 0.5x and 2x best_k (k-means and agglomerative), so articles that stay
    together across granularities end up closest.

    Returns:
        np.ndarray (n_runs x n_articles): one row of cluster labels per informative run.
        Degenerate runs (see is_degenerate) are skipped and counted.
    """
    n_articles, n_features = doc_term_mat_xfm.shape
    label_runs = []
    skipped = {'kmeans': 0, 'dbscan': 0, 'agglomerative': 0}
    eps_scale = [0.8, 1.0, 1.2]            # DBSCAN eps cycles through these multiples
    linkages = ['ward', 'complete']        # 'single' gave one giant cluster plus singletons

    progress_every = max(1, num_groupings // 10)
    for a in range(num_groupings):
        if a % progress_every == 0:
            print(f"Iteration {a}/{num_groupings}")
        
        # Feature subsampling plus a little noise
        feature_mask = np.random.random(n_features) < 0.65
        X = doc_term_mat_xfm[:, feature_mask]
        X = X + np.random.normal(0, 0.01, size=X.shape)

        # This round's number of clusters: 0.5x to 2x best_k
        k_round = int(np.clip(round(best_k * 2 ** np.random.uniform(-1, 1)), 2, n_articles // 2))
        
        # K-means
        kmeans_labels = KMeans(n_clusters=k_round, init=kmeans_init, n_init=k_n_init).fit(X).labels_
        
        # DBSCAN, varying min_samples (2-6) and eps
        min_samples = (a % 5) + 2
        eps = estimate_dbscan_eps(X, min_samples) * eps_scale[(a // 5) % len(eps_scale)]
        dbscan_labels = DBSCAN(eps=eps, min_samples=min_samples).fit(X).labels_
        
        # Agglomerative, alternating linkage
        agg_labels = AgglomerativeClustering(n_clusters=k_round, linkage=linkages[a % len(linkages)]).fit(X).labels_
        
        for name, labels in [('kmeans', kmeans_labels), ('dbscan', dbscan_labels), ('agglomerative', agg_labels)]:
            if is_degenerate(labels):
                skipped[name] += 1
            else:
                label_runs.append(noise_as_singletons(labels))

    print(f"Informative clustering runs: {len(label_runs)} of {3 * num_groupings}. "
          f"Skipped as degenerate (>=90% noise or in one cluster): {skipped}")
    if not label_runs:
        raise RuntimeError("Every clustering run was degenerate; check the LSA output from step 01.")

    return np.array(label_runs)


ABSTAIN = -1  # label for articles that sit out a clustering run (no citation data in a citation run)


def citation_vectors(X_cit, n_components=50, random_state=42):
    """
    Citation matrix -> one unit-length vector per article that shares at least one reference
    or citation link with another article (TF-IDF weighting, so a reference everyone cites
    counts less, then reduced to at most `n_components` dimensions).

    Returns:
        (vectors for those articles, their row numbers)
    """
    from sklearn.feature_extraction.text import TfidfTransformer
    participants = np.where(np.asarray(X_cit.sum(axis=1)).ravel() > 0)[0]
    if len(participants) < 3:
        return np.zeros((len(participants), 1)), participants
    X = TfidfTransformer().fit_transform(X_cit[participants])
    n_comp = min(n_components, min(X.shape) - 1)
    X = TruncatedSVD(n_comp, random_state=random_state).fit_transform(X) if n_comp >= 2 else X.toarray()
    return Normalizer().fit_transform(X), participants


def group_citations_ensemble(cit_vectors, participants, n_articles, n_runs, best_k, kmeans_init, k_n_init):
    """
    `n_runs` clustering runs (alternating k-means and agglomerative) on the citation vectors,
    each on a random 65% of the dimensions plus a little noise and its own number of clusters
    (0.5x to 2x), like the text runs.
    Articles without citation data get ABSTAIN: they don't count for or against anyone.

    Returns:
        np.ndarray (runs x n_articles) of labels; degenerate runs are skipped.
    """
    n_part = len(participants)
    k = max(2, min(int(round(best_k * n_part / n_articles)), n_part - 1))
    linkages = ['ward', 'complete']
    runs, skipped, attempts = [], 0, 0
    while len(runs) < n_runs and attempts < 3 * n_runs:
        feature_mask = np.random.random(cit_vectors.shape[1]) < 0.65
        if feature_mask.sum() < 2:
            feature_mask[:] = True
        X = cit_vectors[:, feature_mask]
        X = X + np.random.normal(0, 0.01, size=X.shape)
        k_round = int(np.clip(round(k * 2 ** np.random.uniform(-1, 1)), 2, n_part - 1))
        if attempts % 2 == 0:
            labels = KMeans(n_clusters=k_round, init=kmeans_init, n_init=k_n_init).fit(X).labels_
        else:
            labels = AgglomerativeClustering(n_clusters=k_round, linkage=linkages[(attempts // 2) % 2]).fit(X).labels_
        attempts += 1
        if is_degenerate(labels):
            skipped += 1
            continue
        full = np.full(n_articles, ABSTAIN)
        full[participants] = labels
        runs.append(full)
    print(f"Citation runs: {len(runs)} informative (base k={k}), {skipped} skipped as degenerate.")
    return np.array(runs, dtype=int).reshape(-1, n_articles)


def gen_edist_matrix(label_runs):
    """
    Co-assignment distance: for each pair of articles, the fraction of the clustering runs they
    both took part in that put them in different clusters (0 = always together, 1 = never together).

    Every article takes part in every text run. In citation runs, articles without citation data
    abstain (label ABSTAIN), so for them the distance comes from the text runs alone.

    This is the normalized Hamming distance between the articles' label sequences. It replaces
    the Levenshtein distance between label strings: every article's string had the same length,
    so the two measures were nearly identical, but Levenshtein had to be computed pair by pair
    in Python. (The strings also used 100 printable characters, so cluster labels 100 apart
    looked identical.)

    Args:
        label_runs (np.ndarray): n_runs x n_articles labels.

    Returns:
        numpy.ndarray: n_articles x n_articles distance matrix.
    """
    n_runs, n_articles = label_runs.shape
    disagree = np.zeros((n_articles, n_articles), dtype=np.float32)
    voted = np.zeros((n_articles, n_articles), dtype=np.float32)
    for labels in label_runs:
        votes = labels != ABSTAIN
        if votes.all():
            disagree += labels[:, None] != labels[None, :]
            voted += 1
        else:
            both = votes[:, None] & votes[None, :]
            disagree += (labels[:, None] != labels[None, :]) & both
            voted += both
    return disagree / np.maximum(voted, 1)


def average_linkage_clusters(edist, best_k, k_range=(1.5, 3.0)):
    """
    Cut the co-assignment distances with average linkage (evidence accumulation clustering,
    Fred & Jain 2005). Average linkage merges two groups only while their members were, on
    average, clustered together often enough, so a single bridging article can't fuse two topics
    (connected components could). The number of groups is the most stable cut, i.e. the one that
    survives the widest range of distance thresholds, among best_k * k_range[0] .. best_k * k_range[1]
    groups (solos count as groups). The range leans fine: in testing, coarser cuts fused
    neighbouring topics more often, and a fused cluster mixes relevant and irrelevant articles.

    Returns:
        (group label per article, cut distance, number of groups including solos)
    """
    n = edist.shape[0]
    d = (edist.astype(np.float64) + edist.T.astype(np.float64)) / 2
    np.fill_diagonal(d, 0)
    Z = linkage(squareform(d, checks=False), method='average')
    heights = Z[:, 2]
    k_lo = min(n - 1, max(2, int(round(best_k * k_range[0]))))
    k_hi = max(k_lo, min(n - 1, int(round(best_k * k_range[1]))))
    ks = np.arange(k_lo, k_hi + 1)
    # k groups = stop after n-k merges, so the cut lies between merge heights n-k-1 and n-k
    lifetimes = heights[n - ks] - heights[n - ks - 1]
    k = int(ks[np.argmax(lifetimes)])
    cut = (heights[n - k - 1] + heights[n - k]) / 2
    labels = fcluster(Z, t=cut, criterion='distance') - 1
    return labels, float(cut), k


def clusters_from_labels(edist, labels, cut):
    """
    networkx graphs for the groups with 2+ articles (largest first), the solo articles, and the
    graph of within-group pairs closer than the cut (used for the clustering coefficient in step 03).
    """
    G_strong = nx.Graph()
    clusters, solo = [], []
    for lab in np.unique(labels):
        members = np.where(labels == lab)[0]
        if len(members) < 2:
            solo.extend(members.tolist())
            continue
        sub = edist[np.ix_(members, members)]
        r, c = np.nonzero(np.triu(sub < cut, k=1))
        g = nx.Graph()
        g.add_nodes_from(members.tolist())
        g.add_weighted_edges_from(zip(members[r].tolist(), members[c].tolist(), sub[r, c].tolist()))
        G_strong.add_nodes_from(g.nodes())
        G_strong.add_edges_from(g.edges(data=True))
        clusters.append(g)
    clusters.sort(key=len, reverse=True)
    return clusters, sorted(solo), G_strong


def assign_clusters_to_data(data, clusters, solo):
    """
    Assigns cluster labels to the data DataFrame.

    Args:
        data (DataFrame): The DataFrame containing the data.
        clusters (list): A list of clusters, where each cluster is represented as a graph.
        solo (list): A list of solo article indices.

    Returns:
        DataFrame: The data DataFrame with cluster labels assigned.
    """
    
    data['cluster'] = ''
    data.reset_index(inplace=True)
    
    for cluster_idx, cluster in enumerate(clusters):
        article_idx = list(cluster.nodes())
        data.loc[article_idx, 'cluster'] = cluster_idx
    
    data.loc[solo, 'cluster'] = 999  # Use 999 for solo articles


def write_cluster_titles(data, clusters, cluster_titles_txt):
    """Write cluster titles to a file."""
    cluster_sort = list(range(len(clusters))) + [999]
    
    with open(cluster_titles_txt, 'w', encoding='utf-8') as f:
        for cluster in cluster_sort:
            cluster_name = cluster if cluster != 999 else 'solo'
            f.write('Cluster {}:\n'.format(cluster_name))
            cluster_values = data.loc[data.cluster == cluster, 'title'].values
            for val in cluster_values:
                f.write(val)
                f.write('\n')
            f.write('\n\n')


def reassign_solos(data, doc_term_mat_xfm, clusters, solo, G_strong, member_quantile=0.9):
    """
    Move a solo article into its closest cluster if it is about as close to that cluster's
    centroid as the cluster's own members are: at most the `member_quantile` (90th percentile)
    of the members' distances to the centroid. Otherwise it stays solo (cluster 999).

    (The old cutoff was a quantile of ALL solo-to-cluster distances pooled together. Each
    solo's distance to its NEAREST cluster is almost always below that, so nearly every
    solo was reassigned, however far it was from the cluster.)
    """
    print(f"Initial number of solo articles: {len(solo)}")
    
    if not solo or not clusters:
        return data, [nx.Graph(cluster) for cluster in clusters], solo, G_strong
    
    # Cosine distance from every solo article to every cluster centroid (one matrix operation)
    centroids = np.array([doc_term_mat_xfm[list(cluster.nodes())].mean(axis=0) for cluster in clusters])
    distances = 1 - cosine_similarity(doc_term_mat_xfm[solo], centroids)
    
    # Each cluster's cutoff: how far its own members typically are from its centroid
    cluster_cutoffs = np.array([
        np.quantile(1 - cosine_similarity(doc_term_mat_xfm[list(cluster.nodes())], centroids[[c]]).ravel(), member_quantile)
        for c, cluster in enumerate(clusters)
    ])
    
    # Prepare new clusters
    new_clusters = [nx.Graph(cluster) for cluster in clusters]
    
    # Reassign solo articles
    reassigned = 0
    new_solo = []
    cluster_col = data.columns.get_loc('cluster')
    for idx, solo_idx in enumerate(solo):
        closest_cluster = np.argmin(distances[idx])
        
        if distances[idx, closest_cluster] <= cluster_cutoffs[closest_cluster]:
            # Reassign to closest cluster
            data.iloc[solo_idx, cluster_col] = closest_cluster
            first_node = next(iter(new_clusters[closest_cluster].nodes()))
            new_clusters[closest_cluster].add_edge(solo_idx, first_node)  # Connect to first node in cluster
            G_strong.add_edge(solo_idx, first_node)
            reassigned += 1
        else:
            new_solo.append(solo_idx)
            data.iloc[solo_idx, cluster_col] = 999  # Ensure it's marked as solo
    
    print(f"Reassigned {reassigned} out of {len(solo)} solo articles.")
    print(f"New number of solo articles: {len(new_solo)}")
    
    return data, new_clusters, new_solo, G_strong


####
##    START
####

# Load preprocessed data
config = load_user_config()
data = load_data(config)

# Seed everything random in this script (feature subsampling, noise, and every KMeans
# call, which falls back to numpy's global RNG). Same data + same seed -> same clusters,
# so a rerun doesn't invalidate a cluster review you've already done.
random_seed = int(config.get('random_seed', 42))
np.random.seed(random_seed)
print(f"Random seed: {random_seed}")

dataset_size_threshold = 500

# Get the configuration parameters
kmeans_init = config.get('kmeans_init', 'k-means++')
kmeans_sim = config.get('kmeans_sim', 'bic')
num_groupings = int(config.get('num_groupings_small', 100)) if data.shape[0] < dataset_size_threshold else int(config.get('num_groupings_large', 35))
k_n_init = int(config.get('k_n_init', 10))
group_iterations = int(config.get('group_iterations', 10))
preprocess_pickle_filename = normalize_path(config.get('preprocess_pickle', './data/text_analysis/large_files/preprocessed_abstracts.pickle'))
edist_abstract_pickle_filename = normalize_path(config.get('edist_abstract_pickle', './data/text_analysis/large_files/edist.pickle'))
cluster_titles_txt = normalize_path(config.get('cluster_titles_txt', './data/text_analysis/clustered_titles.txt'))
clustered_data_txt = normalize_path(config.get('clustered_data_txt', './data/text_analysis/clustered_data.txt'))
clusters_pickle_filename = normalize_path(config.get('clusters_pickle', './data/text_analysis/large_files/clusters.pickle'))

# Load preprocessed abstract data
latent_sa, doc_term_mat_xfm, terms = load_from_pickle(preprocess_pickle_filename)
if doc_term_mat_xfm.shape[0] != data.shape[0]:
    raise ValueError(f"The step 01 output has {doc_term_mat_xfm.shape[0]} articles but the data file has "
                     f"{data.shape[0]}. The data changed since step 01 ran: rerun step 01.")

# Get best k
initial_best_k = determine_best_k_master(doc_term_mat_xfm, group_iterations, kmeans_init, kmeans_sim)

best_k = int(max(initial_best_k, np.log2(data.shape[0])*np.e))  # Ensure that the number of clusters is not too small
print(f"k used for the ensemble: {best_k}")

# Cluster the abstracts many times (ensemble)
label_runs = group_abstracts_ensemble(doc_term_mat_xfm, best_k, num_groupings, kmeans_init, k_n_init)

# Citation view: extra runs that cluster articles by what they cite
refs_by_doi = load_references(config)
if refs_by_doi is not None:
    citation_weight = min(max(float(config.get('citation_weight', 0.3)), 0.0), 0.9)
    X_cit, direct_edges, n_with_refs = citation_structure(data, refs_by_doi)
    cit_vectors, participants = citation_vectors(X_cit, random_state=random_seed)
    coverage = len(participants) / data.shape[0]
    print(f"Citation view: {n_with_refs} articles have reference lists; {len(participants)} ({coverage:.0%}) share "
          f"a reference or a citation link with another article ({len(direct_edges)} direct citations).")
    min_coverage = float(config.get('min_citation_coverage', 0.2))
    if coverage < min_coverage or len(participants) < 10:
        print(f"  Too few articles with citation links (min_citation_coverage: {min_coverage}); citation view skipped.")
    elif citation_weight > 0:
        n_cit_runs = int(round(citation_weight * len(label_runs) / (1 - citation_weight)))
        cit_runs = group_citations_ensemble(cit_vectors, participants, data.shape[0], n_cit_runs,
                                            best_k, kmeans_init, k_n_init)
        if len(cit_runs):
            label_runs = np.vstack([label_runs, cit_runs])

# Calc and save the co-assignment distance matrix
edist = gen_edist_matrix(label_runs)
save_to_pickle(edist, edist_abstract_pickle_filename)

# Clusters: average-linkage cut of the co-assignment distances
cut_k_range = tuple(float(x) for x in config.get('cut_k_range', '1.5, 3').split(','))
group_labels, cut_distance, n_groups = average_linkage_clusters(edist, best_k, cut_k_range)
clusters, solo, G_strong = clusters_from_labels(edist, group_labels, cut_distance)
print(f"Average-linkage cut at distance {cut_distance:.2f} (the most stable cut between "
      f"{cut_k_range[0]}x and {cut_k_range[1]}x the base k): {len(clusters)} clusters, {len(solo)} solo articles.")
print("  For finer or coarser clusters, change cut_k_range in user_config.txt.")

# Assign clusters to data
assign_clusters_to_data(data, clusters, solo)

# Reassign solo articles
data, clusters, solo, G_strong = reassign_solos(data, doc_term_mat_xfm, clusters, solo, G_strong)

# Write cluster titles to a file
write_cluster_titles(data, clusters, cluster_titles_txt)

# Calculate the average clustering score for each cluster
avg_cluster_score = {cluster_idx: nx.algorithms.average_clustering(G_strong.subgraph(cluster))
                     for cluster_idx, cluster in enumerate(clusters)}

# Save clustering data
data.to_csv(clustered_data_txt, sep = '\t', encoding='utf-8', index = False)
save_to_pickle([clusters, avg_cluster_score, G_strong], clusters_pickle_filename)
