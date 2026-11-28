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
    """
    return op.join(*path.replace('\\', '/').split('/'))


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
