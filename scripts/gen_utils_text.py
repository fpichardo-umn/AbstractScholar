#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helpers for the text-analysis phase (scripts/text_analysis) and the snowball extras.
Config/CSV helpers shared with the search phase live in gen_utils_common.py.

Created on Tue Apr  2 09:06:19 2024

@author: Felix Pichardo
"""

import os
import os.path as op
import pickle
import re
import string
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

from scripts.gen_utils_common import *


def get_terms_for_concept(terms, concept_matrix, concept_idx, top_n=10):
    """
    Get the top n terms for a given concept in a concept matrix.

    Parameters:
    terms (list): A list of terms.
    concept_matrix (numpy.ndarray): A concept matrix.
    concept_idx (int): The index of the concept.
    top_n (int, optional): The number of top terms to retrieve. Defaults to 10.

    Returns:
    list: The top n terms for the given concept.
    """
    concept_scores = concept_matrix[concept_idx]
    top_indices = np.argsort(concept_scores)[::-1][:top_n]
    return [terms[i] for i in top_indices]


def load_data(config, clustered_data=False):
    """
    Load preprocessed data.

    Parameters:
    -----------
    config : dict
        Configuration parameters.
    clustered_data : bool, optional
        Whether to load clustered data. Defaults to False.

    Returns:
    --------
    pandas DataFrames containing updated preprocessed data DataFrame
    """
    # Define paths for preprocessed data
    if clustered_data:
        preprocessed_path = config.get('clustered_data_txt', './data/text_analysis/clustered_data.txt')
    else:
        preprocessed_path = config.get('preprocessed_file_path', './data/preprocessed_data.csv')

    # Check if files exist
    if not os.path.exists(preprocessed_path):
        raise FileNotFoundError("The preprocessed data file does not exist.")

    # Load preprocessed data (tab-separated clustered file, or comma-separated preprocessed file)
    try:
        preprocessed_df = read_csv_utf8(preprocessed_path, index_col='orig_index', sep='\t')
    except ValueError:
        preprocessed_df = read_csv_utf8(preprocessed_path, index_col='orig_index')
    
    preprocessed_df.index.name = 'index'
    preprocessed_df['orig_index'] = preprocessed_df.index
    preprocessed_df = replace_nulls(preprocessed_df, preprocessed_df.columns)
    non_text_cols = preprocessed_df.select_dtypes(exclude=['object']).columns
    preprocessed_df[non_text_cols] = preprocessed_df[non_text_cols].astype(int).astype(str)
    preprocessed_df.index = preprocessed_df.index.astype(int).astype(str)
    
    return preprocessed_df


def save_to_pickle(data, file_path):
    """
    Save the specified data to a pickle file at the given file path.

    Args:
    data (list): The data to be serialized and saved.
    file_path (str): The path where the pickle file should be saved.
    """
    # Ensure the directory exists
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    try:
        with open(file_path, 'wb') as file:
            pickle.dump(data, file)
        print(f"Data successfully saved to {file_path}")
    except Exception as e:
        print(f"Failed to save data to {file_path}. Error: {e}")

        
def load_from_pickle(file_path):
    """
    Load data from a pickle file at the given file path.

    Args:
    file_path (str): The path where the pickle file is located.

    Returns:
    data (any): The data loaded from the pickle file.
    """
    try:
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
        print(f"Data successfully loaded from {file_path}")
        return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"Failed to load data from {file_path}. Error: {e}")
        return None


def normalize_path(path):
    """
    Convert a path string with forward or backward slashes to the appropriate OS-specific path format.
    (Splitting on '/' and re-joining dropped the leading '/' of absolute paths, and turned
    'C:/data' into the drive-relative 'C:data' on Windows.)
    """
    return op.normpath(path.replace('\\', '/'))


def validate_data(data, required_columns):
    """
    Validate that the required columns exist in the dataframe.

    Args:
        data (pandas.DataFrame): The data to validate.
        required_columns (list): The list of required columns.

    Raises:
        ValueError: If any of the required columns are missing.
    """
    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing required column: {column}")


# ---------------------------------------------------------------------------
# Search query and inclusion criteria
# ---------------------------------------------------------------------------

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


def parse_search_query(file_path):
    """
    Parse a boolean search query of the form  (a OR b OR "c d") AND (e OR f*) AND ...
    into a list of AND-blocks, each a list of OR-terms (plain strings).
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
            term = re.sub(r'__PHRASE(\d+)__', lambda m: phrases[int(m.group(1))], term.strip()).strip()
            if term:
                block_terms.append(term)
        if block_terms:
            query_blocks.append(block_terms)
    return query_blocks


def process_search_terms(file_path):
    """The search query as a list of AND-blocks, each a list of compiled OR-term regexes."""
    query_blocks = [[re.compile(term_to_regex(term), re.IGNORECASE) for term in block]
                    for block in parse_search_query(file_path)]
    print(f"Search query parsed into {len(query_blocks)} AND-blocks with "
          f"{[len(b) for b in query_blocks]} OR-terms each")
    return query_blocks


def article_matches_query(article_text, query_blocks):
    """True only if every AND-block has at least one matching term."""
    return all(any(rx.search(article_text) for rx in block) for block in query_blocks)


def load_criteria(config):
    """
    Your inclusion criteria, taken as the AND-blocks of the search query (C1, C2, ...).
    Returns a list of (name, [compiled OR-term regexes]); empty if use_search_query is off
    or the query file is missing.
    """
    if not config_bool(config, 'use_search_query', False):
        return []
    path = normalize_path(config.get('search_query_file', './search_query.txt'))
    if not op.exists(path):
        print(f"Search query file {path} not found; no per-criterion columns.")
        return []
    criteria = []
    for i, block in enumerate(parse_search_query(path)):
        name = f"C{i + 1} ({', '.join(block[:2])}{', ...' if len(block) > 2 else ''})"
        criteria.append((name, [re.compile(term_to_regex(term), re.IGNORECASE) for term in block]))
    return criteria


def criteria_matches(data, criteria):
    """articles x criteria (bool): does the title/journal/abstract/keywords match any term of the criterion?"""
    text = data['title'].astype(str) + ' ' + data['journal'].astype(str) + ' ' + data['abstract'].astype(str) + ' ' + \
        data['keywords'].astype(str)
    if 'orig_abstract' in data.columns:
        text = text + ' ' + data['orig_abstract'].astype(str)
    return np.array([[any(rx.search(t) for rx in terms) for _, terms in criteria] for t in text], dtype=bool)


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------

def citation_structure(data, refs_by_doi, min_shared=2):
    """
    Citation links between the articles in `data` (rows in order).

    Returns:
        X (scipy.sparse.csr_matrix, articles x DOIs): article i has a 1 for every DOI it cites
            AND for its own DOI, so 'A cites B' and 'A and B cite the same paper' both appear as
            a shared column. Only DOIs at least `min_shared` articles have are kept (a DOI only
            one article has links nothing).
        direct_edges (list of (i, j)): article i cites article j, both in the corpus.
        n_with_refs (int): articles that have a non-empty reference list.
    """
    from scipy.sparse import csr_matrix
    dois = [normalize_doi(d) for d in data['doi']]
    row_of_doi = {}
    for i, doi in enumerate(dois):
        if doi:
            row_of_doi.setdefault(doi, i)
    
    pairs = set()
    direct_edges = set()
    n_with_refs = 0
    for i, doi in enumerate(dois):
        if not doi:
            continue
        pairs.add((i, doi))
        refs = refs_by_doi.get(doi) or []
        n_with_refs += bool(refs)
        for ref in refs:
            pairs.add((i, ref))
            j = row_of_doi.get(ref)
            if j is not None and j != i:
                direct_edges.add((i, j))
    
    doi_counts = Counter(doi for _, doi in pairs)
    col_of_doi = {doi: c for c, doi in enumerate(sorted(d for d, n in doi_counts.items() if n >= min_shared))}
    kept = [(i, col_of_doi[doi]) for i, doi in pairs if doi in col_of_doi]
    rows = [i for i, _ in kept]
    cols = [c for _, c in kept]
    X = csr_matrix((np.ones(len(kept)), (rows, cols)), shape=(len(dois), len(col_of_doi)))
    return X, sorted(direct_edges), n_with_refs
