# -*- coding: utf-8 -*-
"""
STEP 04: Train Article Group Classifier

This script performs the following tasks:
1. Loads preprocessed data and cluster information
2. Labels articles from your cluster review (R/I/B)
3. Trains an ensemble of classifiers (random forest, gradient boosting, SVM, naive Bayes,
   logistic regression) to predict article relevance
4. Predicts relevance for every article (out-of-fold for labeled articles)
5. Combines the models into one calibrated P(relevant) (final_score) with a small non-negative
   logistic regression ('stacking') trained on how well each model predicted held-out clusters,
   then categorizes: below drop_threshold (default 0.10) Irrelevant -> D; from
   relevant_threshold (default 0.5) Relevant -> K; in between Borderline -> K. D is only
   pre-filled when the models are confident, because dropping a relevant paper costs more than
   reading an irrelevant one. A table of held-out recall at several thresholds is printed so you
   can choose drop_threshold.
6. Exports the articles with pre-filled K/D judgments for your review. Articles in clusters you
   marked R or I are pre-filled K or D from your own label; all others from the classifiers.
   (The classifiers' out-of-fold predictions for your labeled clusters are only used to measure
   accuracy.) The original pre-fill is kept in a 'prefill' column so step 05 can report how
   often you changed it.

Label spreading: besides the classifiers, your cluster labels are spread over a graph of the
articles (each linked to the articles step 02 most often clustered it with, plus direct
citations). It is validated the same way as the classifiers and goes into the stacker like them.

Inclusion criteria: if use_search_query is on, each AND-block of the query is a criterion
(C1, C2, ...). Clusters you marked R meet every criterion; I or B clusters with a 'fails'
entry fail the listed criteria. From these, each criterion gets its own model; the weakest
criterion is one of the stacker's inputs, and the sheet shows it in the 'reason' column.

Features: the LSA vector of the article, plus its highest similarity to an article in a
Relevant cluster OTHER than its own. (Cluster-membership features such as distance to
the article's own centroid and its cluster's coherence were removed: they were 0 for every
unlabeled article and non-zero for every labeled one, so the classifiers learned
'non-zero means labeled' instead of anything about relevance.)

Performance is estimated with grouped cross-validation: whole clusters are held out
together, which is the situation the classifiers face for articles outside the clusters you
labeled. Expect lower numbers than before; the old per-article folds reported ~1.00 because
the held-out articles' cluster-mates were in the training data.

Output:
- Prints performance metrics of each classifier
- categorized_articles.csv with pre-filled K/D judgments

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
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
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
    
    if doc_term_mat_xfm.shape[0] != len(data):
        raise ValueError(f"The step 01 output has {doc_term_mat_xfm.shape[0]} articles but the clustered data has "
                         f"{len(data)}. The data changed since step 01 ran: rerun steps 01-03.")
    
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

def max_sim_to_other_relevant(doc_term_mat_xfm, clusters, relevant_clusters):
    """
    For each article: its highest cosine similarity to an article in a Relevant cluster
    other than its own.

    Excluding the article's own cluster matters. Previously the article itself counted, so
    every article in a Relevant cluster scored 1.0 (its similarity to itself) while articles
    outside the labeled clusters never could; the feature mostly encoded 'is in a Relevant
    cluster' rather than 'looks like relevant work'.
    """
    clusters = np.asarray(clusters).astype(str)
    is_relevant = np.isin(clusters, relevant_clusters)
    if not is_relevant.any():
        print("Warning: no clusters were marked Relevant (R); similarity-to-relevant feature set to 0.")
        return np.zeros(doc_term_mat_xfm.shape[0])
    
    sims = cosine_similarity(doc_term_mat_xfm, doc_term_mat_xfm[is_relevant])
    same_cluster = clusters[:, None] == clusters[is_relevant][None, :]
    max_other = np.where(same_cluster, -np.inf, sims).max(axis=1)
    
    # Articles in the only Relevant cluster have no 'other' relevant article: for them,
    # leave out just the article itself
    no_other = np.isinf(max_other)
    if no_other.any():
        sims_without_self = sims.copy()
        relevant_rows = np.where(is_relevant)[0]
        sims_without_self[relevant_rows, np.arange(len(relevant_rows))] = -np.inf
        max_other[no_other] = sims_without_self[no_other].max(axis=1)
        max_other[np.isinf(max_other)] = 0  # a Relevant cluster with a single article
        print(f"Note: only one Relevant cluster covers {no_other.sum()} articles; their similarity "
              "feature leaves out only the article itself.")
    
    return max_other


def prepare_features(data, doc_term_mat_xfm, relevant_clusters):
    """Features for the classifier: LSA vector + similarity to other Relevant clusters."""
    max_similarities = max_sim_to_other_relevant(doc_term_mat_xfm, data['cluster'], relevant_clusters)
    features = np.hstack([doc_term_mat_xfm, max_similarities.reshape(-1, 1)])
    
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
    """
    Fresh (unfitted) model. SVM and naive Bayes are bagged. Random forest and gradient
    boosting are ensembles already, and logistic regression is stable, so they are used as is.
    """
    if name not in ('svm', 'nb'):
        return clone(classifier)
    return BaggingClassifier(
        estimator=clone(classifier),
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        random_state=random_state_clf
    )


def fit_and_predict(model, X_train, y_train, X_test):
    """
    Fit, then return (probabilities in CLASS_IDS order, predicted class ids).
    If the training data holds only one class (possible when whole clusters are held out),
    every test article is predicted as that class.
    """
    if len(np.unique(y_train)) < 2:
        proba = np.zeros((X_test.shape[0], N_CLASSES))
        proba[:, y_train[0]] = 1
        return proba, np.full(X_test.shape[0], y_train[0])
    model.fit(X_train, y_train)
    return predict_proba_fixed(model, X_test), model.predict(X_test)


def make_cv_splits(X_known, y_known, groups, n_splits, random_state_clf):
    """
    Cross-validation folds that hold out whole clusters (groups) at a time.
    Falls back to ordinary stratified folds if there are fewer than 2 labeled clusters.
    """
    n_groups = len(np.unique(groups))
    if n_groups >= 2:
        cv = StratifiedGroupKFold(n_splits=min(n_splits, n_groups), shuffle=True, random_state=random_state_clf)
        print(f"Cross-validation: {min(n_splits, n_groups)} folds, whole clusters held out ({n_groups} labeled clusters)")
        return list(cv.split(X_known, y_known, groups))
    print("Warning: fewer than 2 labeled clusters, so cross-validation can't hold out whole clusters; "
          "using per-article folds (the scores below will be optimistic).")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state_clf)
    return list(cv.split(X_known, y_known))


def report_metrics(name, y_test, y_pred):
    """Print accuracy/precision/recall/F1 of held-out predictions. Returns F1 (it weights the ensemble)."""
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    print(f"Classifier: {name}")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1 Score: {f1:.2f}")
    print("--------------------")
    return f1


def build_graph(edist, data, refs_by_doi, n_neighbors=15, citation_edge_weight=0.5):
    """
    Graph for label spreading. Each article is linked to its `n_neighbors` strongest co-assignment
    partners from step 02 (weight = share of clustering runs they were together), plus a link of
    weight `citation_edge_weight` between articles where one cites the other.
    """
    from scipy.sparse import csr_matrix
    n = edist.shape[0]
    affinity = 1 - edist
    np.fill_diagonal(affinity, 0)
    k = min(n_neighbors, n - 1)
    neighbours = np.argpartition(-affinity, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = neighbours.ravel()
    W = csr_matrix((affinity[rows, cols], (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)
    
    n_direct = 0
    if refs_by_doi:
        _, direct_edges, _ = citation_structure(data, refs_by_doi)
        if direct_edges:
            i, j = np.array(direct_edges).T
            E = csr_matrix((np.full(len(i), citation_edge_weight), (i, j)), shape=(n, n))
            W = W.maximum(E.maximum(E.T))
            n_direct = len(direct_edges)
    W.eliminate_zeros()
    print(f"Label-spreading graph: {n} articles, {W.nnz // 2} links ({n_direct} direct citations).")
    return W


def load_graph(config, data, refs_by_doi):
    """The label-spreading graph, or None if step 02's co-assignment matrix isn't available."""
    path = normalize_path(config.get('edist_abstract_pickle', './data/text_analysis/large_files/edist.pickle'))
    if not op.exists(path):
        print(f"No co-assignment matrix at {path}; label spreading skipped.")
        return None
    edist = load_from_pickle(path)
    if edist is None or edist.shape[0] != len(data):
        print("The co-assignment matrix doesn't match the data (rerun step 02); label spreading skipped.")
        return None
    return build_graph(edist, data, refs_by_doi)


def label_spread(W, seed_idx, seed_labels, n_classes, alpha=0.5, n_iter=50, unreached_weight=0.1):
    """
    Spread known labels over the graph W (Zhou et al., 2004): each article repeatedly takes on a
    weighted mix of its neighbours' class scores, while seeds keep pulling toward their own label.

    Args:
        W: symmetric sparse affinity matrix (articles x articles)
        seed_idx: rows with a known label; seed_labels: their class ids (0..n_classes-1)
        alpha: how much an article listens to its neighbours (vs. its own seed label). 0.5 did
            best in testing; at 0.9 the larger class flooded the graph (even seeds of the smaller
            class came out near 50/50).
        unreached_weight: articles the labels barely reach are pulled toward the seeds' class mix
            ('don't know') instead of following a tiny leak of label mass.

    Returns:
        articles x n_classes probabilities.
    """
    from scipy.sparse import diags
    n = W.shape[0]
    seed_idx = np.asarray(seed_idx)
    seed_labels = np.asarray(seed_labels).astype(int)
    degree = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt = np.where(degree > 0, 1 / np.sqrt(np.maximum(degree, 1e-12)), 0)
    S = diags(inv_sqrt) @ W @ diags(inv_sqrt)
    
    Y = np.zeros((n, n_classes))
    Y[seed_idx, seed_labels] = 1
    F = Y.copy()
    for _ in range(n_iter):
        F = alpha * (S @ F) + (1 - alpha) * Y
    
    prior = np.bincount(seed_labels, minlength=n_classes) / len(seed_labels)
    mass = F.sum(axis=1, keepdims=True)
    pad = unreached_weight * mass.mean()
    return (F + pad * prior) / (mass + pad)


def parse_fails(value, n_criteria):
    """
    The 'fails' cell of the cluster sheet -> set of criterion numbers, e.g. '3', 'C3', '1, 3' -> {1, 3}.
    Raises ValueError for numbers outside 1..n_criteria or for text that isn't criterion numbers.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    if re.sub(r'[\sCc0-9,;.]', '', text):
        raise ValueError(f"not criterion numbers: {value!r}")
    numbers = {int(float(x)) for x in re.findall(r'\d+(?:\.0)?', text)}
    bad = [x for x in numbers if not 1 <= x <= n_criteria]
    if bad or not numbers:
        raise ValueError(f"criterion numbers must be 1-{n_criteria}: {value!r}")
    return numbers


def criterion_labels(data, n_criteria, relevant_clusters, fails_by_part):
    """
    articles x criteria: 1 = meets the criterion, 0 = fails it, -1 = unknown.
    Clusters you marked R meet every criterion. Clusters with a 'fails' entry fail the listed
    criteria and meet the others. Everything else is unknown.
    """
    Y = np.full((len(data), n_criteria), -1)
    clusters = data['cluster'].astype(str).values
    Y[np.isin(clusters, relevant_clusters)] = 1
    for part, fails in fails_by_part.items():
        rows = clusters == part
        Y[rows] = 1
        for c in fails:
            Y[rows, c - 1] = 0
    return Y


def predict_criteria(criteria, Y_crit, crit_match, features, graph, groups, random_state_clf, n_splits=5):
    """
    Probability that each article meets each criterion: the average of label spreading over the
    graph and a logistic regression on the article features plus 'matches the criterion's query
    terms' (a hint the model weighs, not a rule). A criterion no cluster was marked as failing
    can't be learned and is left as NaN.

    Articles the criterion was learned from get held-out predictions (whole clusters held out, like
    the classifiers), so the stacker sees honest values for them.
    """
    groups = np.asarray(groups)
    n, n_crit = Y_crit.shape
    proba = np.full((n, n_crit), np.nan)

    def fit_predict(train_rows, y_train, predict_rows, X):
        lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=random_state_clf)
        p = lr.fit(X[train_rows], y_train).predict_proba(X[predict_rows])[:, list(lr.classes_).index(1)]
        if graph is not None:
            p = (p + label_spread(graph, train_rows, y_train, 2)[predict_rows, 1]) / 2
        return p

    for c, (name, _) in enumerate(criteria):
        known = np.where(Y_crit[:, c] >= 0)[0]
        y = Y_crit[known, c]
        if len(np.unique(y)) < 2:
            print(f"  {name}: no reviewed cluster fails it (see the 'fails' column); not modelled.")
            continue
        X = np.hstack([features, crit_match[:, [c]].astype(float)])
        p = fit_predict(known, y, np.arange(n), X)
        n_groups = len(np.unique(groups[known]))
        if n_groups >= 2:
            cv = StratifiedGroupKFold(n_splits=min(n_splits, n_groups), shuffle=True, random_state=random_state_clf)
            for tr, te in cv.split(known, y, groups[known]):
                if len(np.unique(y[tr])) < 2:
                    p[known[te]] = y[tr].mean()
                else:
                    p[known[te]] = fit_predict(known[tr], y[tr], known[te], X)
        proba[:, c] = p
        print(f"  {name}: learned from {int((y == 1).sum())} articles that meet it and {int((y == 0).sum())} that fail it.")
    return proba


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def fit_nonneg_logistic(Z, y, l2=1.0):
    """
    Logistic regression whose weights can't be negative (the intercept can). With correlated models
    an ordinary fit can give one of them a negative weight, which makes no sense ('the more this
    model thinks it's relevant, the less likely it is') and can misbehave on new articles.
    Non-negative weights are the standard fix for stacking (Breiman, 1996).
    Returns (weights, intercept).
    """
    from scipy.optimize import minimize
    from scipy.special import expit
    k = Z.shape[1]
    def loss_and_grad(params):
        w, b = params[:k], params[k]
        s = Z @ w + b
        p = expit(s)
        loss = np.sum(np.logaddexp(0, s) - y * s) + 0.5 * l2 * np.sum(w ** 2)
        grad = np.append(Z.T @ (p - y) + l2 * w, np.sum(p - y))
        return loss, grad
    x0 = np.append(np.full(k, 0.1), 0.0)
    result = minimize(loss_and_grad, x0, jac=True, method='L-BFGS-B', bounds=[(0, None)] * k + [(None, None)])
    return result.x[:k], result.x[k]


def stack_predictions(all_predictions, model_names, weakest_criterion, labels, groups, f1_scores,
                      random_state_clf, n_splits=5):
    """
    Combine the models into one calibrated P(relevant) with a small logistic regression
    ('stacking'). Its inputs are, for each model, its held-out odds of Relevant vs Irrelevant (as a
    logit), plus the weakest-criterion probability if criteria were modelled. It is trained on the
    articles in clusters you marked R or I, so it learns how far to trust each model from how well
    that model predicted clusters it hadn't seen. Weights are kept non-negative.
    (This replaces a hand-weighted blend whose categories were cut relative to the score distribution.)

    The stacker is itself validated by holding out whole clusters, and those held-out
    probabilities are returned for the labeled articles (they feed the recall report).

    Returns:
        (P(relevant) for every article, held-out P(relevant) for R/I articles (NaN elsewhere) or None)
    """
    from scipy.special import expit
    rel, irr = CLASS_IDS['relevant'], CLASS_IDS['irrelevant']
    cols = [logit((P[:, rel] + 1e-6) / (P[:, rel] + P[:, irr] + 2e-6)) for P in all_predictions]
    names = list(model_names)
    if weakest_criterion is not None:
        cols.append(logit(weakest_criterion))
        names.append('weakest criterion')
    Z = np.column_stack(cols)
    n = Z.shape[0]

    train_idx = np.where(np.isin(labels, [rel, irr]))[0]
    y = (labels[train_idx] == rel).astype(float)
    if len(np.unique(y)) < 2 or min(y.sum(), len(y) - y.sum()) < 3:
        print("Warning: the stacker needs articles from both R and I clusters (at least 3 of each); "
              "using the F1-weighted average of the models instead. P(relevant) is then not calibrated.")
        weighted = np.average(all_predictions, axis=0, weights=calculate_weights(f1_scores))
        return weighted[:, rel], None

    held_out = np.full(n, np.nan)
    for tr, te in make_cv_splits(Z[train_idx], y, np.asarray(groups)[train_idx], n_splits, random_state_clf):
        if len(np.unique(y[tr])) < 2:
            held_out[train_idx[te]] = y[tr].mean()
        else:
            w, b = fit_nonneg_logistic(Z[train_idx[tr]], y[tr])
            held_out[train_idx[te]] = expit(Z[train_idx[te]] @ w + b)

    w, b = fit_nonneg_logistic(Z[train_idx], y)
    p_relevant = expit(Z @ w + b)
    p_relevant[train_idx] = held_out[train_idx]

    print("Stacker weights (how much each model counts in P(relevant); 0 = ignored):")
    for name, weight in zip(names, w):
        print(f"  {name:26s} {weight:.2f}")
    return p_relevant, held_out


def report_prefill_rule(held_out, labels, drop_threshold):
    """
    How the D rule would do on clusters the models weren't trained on, from the stacker's held-out
    predictions for the articles in your R and I clusters.
    """
    if held_out is None:
        return
    rel = (labels == CLASS_IDS['relevant']) & ~np.isnan(held_out)
    irr = (labels == CLASS_IDS['irrelevant']) & ~np.isnan(held_out)
    if rel.sum() == 0 or irr.sum() == 0:
        return
    print("Pre-fill rule on held-out clusters (articles in your R/I clusters, predicted without their cluster):")
    print("  D below   relevant kept (recall)   irrelevant pre-filled D   relevant wrongly D")
    for t in sorted({0.05, 0.10, 0.15, 0.20, 0.30, drop_threshold}):
        marker = '  <- drop_threshold' if np.isclose(t, drop_threshold) else ''
        print(f"  {t:7.2f}   {np.mean(held_out[rel] >= t):20.1%}   {np.mean(held_out[irr] < t):23.1%}   "
              f"{int(np.sum(held_out[rel] < t)):>6d} of {int(rel.sum())}{marker}")
    print("  Calibration (held-out P(relevant) vs share actually in R clusters):")
    both = rel | irr
    for lo, hi in [(0, drop_threshold), (drop_threshold, 0.5), (0.5, 1.01)]:
        m = both & (held_out >= lo) & (held_out < hi)
        if m.sum():
            print(f"    P {lo:.2f}-{min(hi, 1):.2f}: {int(m.sum()):5d} articles, mean predicted {held_out[m].mean():.2f}, "
                  f"actually relevant {np.mean(labels[m] == CLASS_IDS['relevant']):.2f}")
    print("  (These are clusters like the ones you reviewed. Solo articles and clusters not on the review "
          "sheet are harder, so expect somewhat lower recall there. Set drop_threshold in user_config.txt.)")


def train_multiple_classifiers(features, labels, known_mask, groups, random_state_clf, graph=None, n_splits=5, n_estimators=10, max_samples=0.8, max_features=0.8):
    """
    Returns one (n_articles x 3) probability array per classifier:
    - articles with a cluster label get out-of-fold predictions (never predicted by a model trained on
      them or on their cluster-mates)
    - articles without a label get predictions from a model trained on all labeled articles
    
    groups: each article's cluster id (labeled articles are held out cluster by cluster).
    graph: label-spreading graph (see build_graph), or None to skip label spreading.
    
    Returns (predictions per model, held-out F1 per model, model names).
    """
    classifiers = [
        ('rf', RandomForestClassifier(n_estimators=200, random_state=random_state_clf)),
        # HistGradientBoosting: same idea as GradientBoosting, ~20x faster here
        ('gb', HistGradientBoostingClassifier(random_state=random_state_clf)),
        ('svm', SVC(probability=True, random_state=random_state_clf)),
        ('nb', GaussianNB()),
        ('lr', LogisticRegression(max_iter=1000, random_state=random_state_clf)),
    ]
    
    known_idx = np.where(known_mask)[0]
    unknown_idx = np.where(~known_mask)[0]
    X_known, y_known = features[known_idx], labels[known_idx]
    splits = make_cv_splits(X_known, y_known, np.asarray(groups)[known_idx], n_splits, random_state_clf)
    
    all_predictions = []
    f1_scores = []
    model_names = [name for name, _ in classifiers]
    for name, classifier in classifiers:
        predictions = np.zeros((len(features), N_CLASSES))
        all_y_test = []
        all_y_pred = []
        
        for train_index, test_index in splits:
            model = build_model(name, classifier, random_state_clf, n_estimators, max_samples, max_features)
            proba, y_pred = fit_and_predict(model, X_known[train_index], y_known[train_index], X_known[test_index])
            
            # Place fold predictions at the articles' real row positions
            predictions[known_idx[test_index]] = proba
            all_y_test.extend(y_known[test_index])
            all_y_pred.extend(y_pred)
        
        # Articles in clusters you didn't label: train on all labeled articles, then predict
        if len(unknown_idx) > 0:
            model = build_model(name, classifier, random_state_clf, n_estimators, max_samples, max_features)
            predictions[unknown_idx], _ = fit_and_predict(model, X_known, y_known, features[unknown_idx])
        
        f1_scores.append(report_metrics(name, all_y_test, all_y_pred))
        all_predictions.append(predictions)
    
    # Label spreading over the graph, held out cluster by cluster exactly like the classifiers
    if graph is not None:
        predictions = np.zeros((len(features), N_CLASSES))
        all_y_test, all_y_pred = [], []
        for train_index, test_index in splits:
            proba = label_spread(graph, known_idx[train_index], y_known[train_index], N_CLASSES)
            predictions[known_idx[test_index]] = proba[known_idx[test_index]]
            all_y_test.extend(y_known[test_index])
            all_y_pred.extend(proba[known_idx[test_index]].argmax(axis=1))
        if len(unknown_idx) > 0:
            predictions[unknown_idx] = label_spread(graph, known_idx, y_known, N_CLASSES)[unknown_idx]
        f1_scores.append(report_metrics('graph (label spreading)', all_y_test, all_y_pred))
        all_predictions.append(predictions)
        model_names.append('graph (label spreading)')
    
    return all_predictions, f1_scores, model_names


def combine_predictions(all_predictions, model_names, f1_scores, labels, groups, random_state_clf,
                        crit_proba=None, crit_cols=None, crit_names=None):
    """
    One row per article:
    - prob_irrelevant / prob_relevant / prob_borderline: the models' F1-weighted average (for reference)
    - C1_prob, ...: probability of meeting each modelled criterion, and the weakest one
    - final_score: the stacker's calibrated P(relevant) (see stack_predictions)
    
    (The old hand-weighted score, including a penalty for similarity to Irrelevant cluster
    centroids, is gone: label spreading carries 'close to clusters you marked I', and the stacker
    decides how much each model counts.)
    
    Returns (prediction_df, held-out P(relevant) for the R/I articles or None).
    """
    weighted = np.average(all_predictions, axis=0, weights=calculate_weights(f1_scores))
    prediction_df = pd.DataFrame(index=range(weighted.shape[0]))
    prediction_df['prob_irrelevant'] = weighted[:, CLASS_IDS['irrelevant']]
    prediction_df['prob_relevant'] = weighted[:, CLASS_IDS['relevant']]
    prediction_df['prob_borderline'] = weighted[:, CLASS_IDS['borderline']]
    
    # Inclusion criteria: an article has to meet every one, so the stacker gets the weakest.
    # Criteria no cluster was marked as failing aren't modelled (NaN).
    weakest = None
    if crit_proba is not None and not np.isnan(crit_proba).all():
        modelled = ~np.isnan(crit_proba).all(axis=0)
        for c, col in enumerate(crit_cols):
            if modelled[c]:
                prediction_df[col] = crit_proba[:, c]
        modelled_proba = crit_proba[:, modelled]
        weakest = modelled_proba.min(axis=1)
        prediction_df['weakest_criterion'] = np.array(crit_names)[modelled][modelled_proba.argmin(axis=1)]
        prediction_df['weakest_criterion_prob'] = weakest
    
    p_relevant, held_out = stack_predictions(all_predictions, model_names, weakest, labels, groups,
                                             f1_scores, random_state_clf)
    prediction_df['final_score'] = p_relevant
    return prediction_df, held_out

def calculate_weights(f1_scores):
    total = sum(f1_scores)
    if total == 0:
        return [1 / len(f1_scores)] * len(f1_scores)  # all F1 = 0: weigh classifiers equally
    return [score / total for score in f1_scores]


def categorize_articles(prediction_df, drop_threshold, relevant_threshold):
    """
    Category from the calibrated P(relevant) (final_score):
      below drop_threshold          -> Irrelevant (pre-filled D)
      at least relevant_threshold   -> Relevant   (K)
      in between                    -> Borderline (K)
    D is pre-filled only when the models are confident: dropping a relevant paper costs far more
    than reading an extra irrelevant one. (Categories used to be cut relative to the score
    distribution, so the lowest-scoring group was called Irrelevant however many were relevant.)
    """
    p = prediction_df['final_score']
    prediction_df['category'] = np.where(p < drop_threshold, 'Irrelevant',
                                         np.where(p >= relevant_threshold, 'Relevant', 'Borderline'))
    print(f"Categories (drop_threshold {drop_threshold}, relevant_threshold {relevant_threshold}): "
          + ', '.join(f"{k} {v}" for k, v in prediction_df['category'].value_counts().items()))
    return prediction_df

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
    
    # Per-criterion probabilities (C1_prob, C2_prob, ...) if the criteria were modelled
    crit_cols = [col for col in categorized_data.columns if re.fullmatch(r'C\d+_prob', str(col))]
    
    # Create a new DataFrame with selected columns
    export_df = categorized_data[columns_to_export + crit_cols].copy()
    
    # Why each article got its pre-fill
    def describe(row):
        if row['label'] == 'relevant':
            text = 'your cluster label (R)'
        elif row['label'] == 'irrelevant':
            text = 'your cluster label (I)'
        else:
            text = f"models: {row['category']} (P relevant {row['final_score']:.2f})"
        if isinstance(row.get('weakest_criterion'), str):
            text += f"; weakest criterion {row['weakest_criterion']}: {row['weakest_criterion_prob']:.2f}"
        return text
    export_df['reason'] = categorized_data.apply(describe, axis=1)
    
    # Sort the DataFrame by final_score in ascending order
    export_df = export_df.sort_values('final_score', ascending=True)
    
    # Process search query if enabled in config
    if use_search_query:
        search_query_file = normalize_path(config.get('search_query_file', './search_query.txt'))
        query_blocks = process_search_terms(search_query_file)
    
    query_overrides = 0
    
    # Add a new column for user judgment and prepopulate based on category and final_score
    def assign_judgment(row):
        """Returns (K or D, where it came from)."""
        nonlocal query_overrides
        label = row['label']
        if label == 'relevant':
            return 'K', 'your cluster label (R)'
        if label == 'irrelevant' or row['category'] == 'Irrelevant':
            if use_search_query:
                article_text = f"{row['title']} {row['journal']} {row['orig_abstract']} {row['keywords']}"
                if article_matches_query(article_text, query_blocks):
                    query_overrides += 1
                    return 'K', 'search query'  # Keep if the title/abstract/keywords satisfy the full search query
            return 'D', ('your cluster label (I)' if label == 'irrelevant' else 'classifier')
        # Relevant or Borderline: K (D only when the models are confident, see categorize_articles)
        return 'K', 'classifier'
    
    judged = export_df.apply(assign_judgment, axis=1)
    export_df['user_judgment'] = [judgment for judgment, _ in judged]
    export_df['prefill_source'] = [source for _, source in judged]
    export_df['prefill'] = export_df['user_judgment']  # untouched copy: step 05 reports how often you changed it
    
    # Reorder columns to put user_judgment at the end
    columns_to_export.remove('title')
    columns_order = columns_to_export + crit_cols + ['reason', 'prefill', 'prefill_source', 'user_judgment', 'title']
    export_df = export_df[columns_order]
    
    # Export to CSV
    export_df.to_csv(output_file, index=False)
    
    print(f"Data exported to {output_file}")
    print("User judgments prepopulated:")
    print("- K / D from your cluster label for articles in clusters you marked R / I")
    print("- all other articles from the models: 'D' if P(relevant) is below drop_threshold (Irrelevant), "
          "'K' otherwise (Borderline or Relevant)")
    for source, n in export_df['prefill_source'].value_counts().items():
        print(f"  {n} articles pre-filled from: {source}")
    if use_search_query:
        print(f"- 'K' for Irrelevant cases that satisfy the full search query ({query_overrides} articles)")


def get_user_defined_clusters(config, n_criteria=0):
    """
    Read the user-defined cluster judgments from a CSV file and return lists of
    relevant, irrelevant, and borderline clusters as individual cluster names.

    Args:
    config (dict): Configuration dictionary containing the file path.
    n_criteria (int): Number of inclusion criteria (for checking the optional 'fails' column).

    Returns:
    tuple: Lists of relevant, irrelevant, and borderline clusters as individual cluster names,
    and a dict {cluster name: set of criterion numbers it fails} from the 'fails' column.
    """
    file_path = config.get('cluster_judgments_file', 'data/text_review_clusters.csv')

    def process_cluster_id(cluster_id):
        # 'merged_3_7' -> ['3', '7'];  3, 3.0 or '3' -> ['3']
        # (numpy integers used to match neither branch of the old check and silently gave [])
        cluster_id = str(cluster_id).strip()
        if cluster_id.startswith('merged'):
            return cluster_id.split('_')[1:]
        return [str(int(float(cluster_id)))]

    try:
        df = read_csv_utf8(file_path)

        relevant_clusters = []
        irrelevant_clusters = []
        borderline_clusters = []
        blank_clusters = []
        invalid_judgments = []
        fails_by_part = {}
        invalid_fails = []
        ignored_fails = 0

        for _, row in df.iterrows():
            cluster_id = row['cluster_id']
            raw_judgment = row['user_judgment']
            judgment = '' if pd.isna(raw_judgment) else str(raw_judgment).strip().upper()
            
            cluster_names = process_cluster_id(cluster_id)
            
            # Optional 'fails' column: which criteria an I or B cluster fails
            fails_cell = row['fails'] if 'fails' in df.columns else None
            if n_criteria:
                try:
                    fails = parse_fails(fails_cell, n_criteria)
                except ValueError as e:
                    invalid_fails.append((cluster_id, str(e)))
                    fails = set()
                if fails and judgment not in ('I', 'B'):
                    invalid_fails.append((cluster_id, f"'fails' is only for clusters marked I or B (this one is {judgment or 'blank'})"))
                elif fails:
                    for part in cluster_names:
                        fails_by_part[part] = fails
            elif str(fails_cell if fails_cell is not None else '').strip() not in ('', 'nan'):
                ignored_fails += 1
            
            if judgment == 'R':
                relevant_clusters.extend(cluster_names)
            elif judgment == 'I':
                irrelevant_clusters.extend(cluster_names)
            elif judgment == 'B':
                borderline_clusters.extend(cluster_names)
            elif judgment == '':
                blank_clusters.append(cluster_id)
            else:
                invalid_judgments.append((cluster_id, raw_judgment))

        # Anything other than R, I, B or blank used to be ignored silently
        if invalid_judgments:
            print(f"Error: {len(invalid_judgments)} clusters in {file_path} have a user_judgment that is not R, I or B:")
            for cluster_id, value in invalid_judgments:
                print(f"  cluster {cluster_id}: {value!r}")
            print("Fix these (leave a cell blank to skip that cluster) and rerun.")
            sys.exit(1)
        
        if invalid_fails:
            print(f"Error: {len(invalid_fails)} clusters in {file_path} have a 'fails' entry that can't be used:")
            for cluster_id, problem in invalid_fails:
                print(f"  cluster {cluster_id}: {problem}")
            print(f"Use criterion numbers 1-{n_criteria} (e.g. '3' or '1, 3') on I or B clusters, or leave it blank, and rerun.")
            sys.exit(1)
        if ignored_fails:
            print(f"Note: {ignored_fails} 'fails' entries ignored: no criteria are defined (use_search_query is off "
                  "or the query file is missing).")
        
        if not (relevant_clusters or irrelevant_clusters or borderline_clusters):
            print(f"Error: no cluster in {file_path} has a judgment yet. Fill in R, I or B and rerun.")
            sys.exit(1)
        
        print(f"Cluster judgments read: {len(relevant_clusters)} R, {len(irrelevant_clusters)} I, "
              f"{len(borderline_clusters)} B (merged clusters count once per part), {len(blank_clusters)} blank.")
        if blank_clusters:
            print("  Blank clusters are left unlabeled: their articles are predicted by the classifiers only.")
        if fails_by_part:
            print(f"  'fails' entries on {len(fails_by_part)} cluster parts.")
        
        return relevant_clusters, irrelevant_clusters, borderline_clusters, fails_by_part

    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found. Run step 03 first, then fill in its user_judgment column.")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print(f"Error: The file {file_path} is empty.")
        sys.exit(1)
    except KeyError as e:
        print(f"Error: The file is missing a required column: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred while reading {file_path}: {e}")
        sys.exit(1)
    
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


# (term_to_regex, process_search_terms and article_matches_query now live in gen_utils_text.py,
# shared with define_clusters.py)


config = load_user_config()
data, latent_sa, doc_term_mat_xfm, terms, group_centroids, merged_clusters_info, sorted_all_coherences = load_data_and_clusters(config)

# Set random state for reproducibility
random_state_clf = 42

# Inclusion criteria (AND-blocks of the search query; empty if use_search_query is off)
criteria = load_criteria(config)

# Get user-defined clusters
relevant_clusters, irrelevant_clusters, borderline_clusters, fails_by_part = get_user_defined_clusters(config, len(criteria))

data = label_articles(data, relevant_clusters, irrelevant_clusters, borderline_clusters)

features, labels, known_mask = prepare_features(data, doc_term_mat_xfm, relevant_clusters)

# Graph for label spreading: step 02's co-assignment matrix plus direct citations
refs_by_doi = load_references(config)
graph = load_graph(config, data, refs_by_doi)

groups = data['cluster'].astype(str).values
all_predictions, f1_scores, model_names = train_multiple_classifiers(features, labels, known_mask, groups,
                                                                     random_state_clf, graph=graph)

# One model per inclusion criterion, learned from R clusters and the 'fails' column
crit_proba, crit_cols, crit_names = None, [], []
if criteria:
    print("Inclusion criteria (AND-blocks of your search query):")
    crit_match = criteria_matches(data, criteria)
    Y_crit = criterion_labels(data, len(criteria), relevant_clusters, fails_by_part)
    crit_proba = predict_criteria(criteria, Y_crit, crit_match, features, graph, groups, random_state_clf)
    crit_cols = [f"C{c + 1}_prob" for c in range(len(criteria))]
    crit_names = [name for name, _ in criteria]

# One calibrated P(relevant) from all models (stacking), then the asymmetric K/D thresholds
prediction_df, held_out = combine_predictions(all_predictions, model_names, f1_scores, labels, groups, random_state_clf,
                                              crit_proba, crit_cols, crit_names)
drop_threshold = float(config.get('drop_threshold', 0.10))
relevant_threshold = float(config.get('relevant_threshold', 0.5))
report_prefill_rule(held_out, labels, drop_threshold)

categorized_data = categorize_articles(prediction_df, drop_threshold, relevant_threshold)

combined_df = combine_data_and_predictions(data, categorized_data)

export_categorized_data(combined_df, config)