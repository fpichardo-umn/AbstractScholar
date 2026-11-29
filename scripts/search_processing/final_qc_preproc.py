#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 05: FINAL QUALITY CHECKS

This script is the final quality control (QC) step in the data preprocessing pipeline:
1. Loads the user configuration and preprocessed data.
2. If a review CSV file exists, it processes entries marked for removal ('R') and addition ('A').
3. Removes 'hollow' data entries (entries with insufficient information) and grey literature.
4. Performs a series of quality checks on the data, flagging any entries that need review.
5. Backs up and saves the updated preprocessed data and removal log.

Quality checks include:
- Checking the length of the abstract.
- Checking the publication year.
- Checking the language of the article.
- Flagging articles with missing DOIs.

It also collects each article's reference list from Crossref (references_file), used by the
citation features in text analysis. This is one request per DOI, and none for articles that
data_retrieval.py already looked up (same URL, so they come from the API cache). Turn it off
with 'fetch_references: False'.

Configuration parameters:
- duplicates_review_csv
- hollow_flag
- min_abstract_length
- min_publication_year
- max_publication_year
- allowed_languages

NEXT STEP:
If any entries are flagged for review during the final QC, you should review these entries and the removal log.
Fix any issues directly in the preprocessed data and continue to the next step in the pipeline: text analysis.

Created on Tue Apr 2 23:05:09 2024

@author: Felix Pichardo
"""

import sys
import os
import os.path as op

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_search import *


def check_abstract_length(df, min_length=100):
    """Check if the abstract length is within the specified range."""
    
    df['abstract_length'] = df['abstract'].apply(lambda x: len(x.split()))
    df['abstract_check']  = df['abstract_length'].apply(lambda x: x <= min_length)


def check_publication_year(df, min_year=1900, max_year=2024):
    """Check if the publication year is within the specified range (blank/invalid years are flagged)."""
    def year_ok(x):
        try:
            return min_year <= int(float(x)) <= max_year
        except (TypeError, ValueError):
            return False
    df['year_check'] = ~df['year'].apply(year_ok)


def check_language(df, config):
    """Check if the article's language is within the allowed list."""
    allowed_languages = config_list(config, 'languages', 'english')
    df['language_check'] = df['language'].apply(lambda x: x.lower() not in allowed_languages if x else False)


def check_missing_doi(df):
    """Flag articles with missing DOIs."""
    df['doi_check'] = df['doi'].apply(lambda x: x.strip() == '')


def perform_quality_checks(df, config):
    """Perform all quality checks and flag entries for review.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing publication metadata.
    config : dict
        Configuration settings
    """
    
    check_abstract_length(df, min_length = int(config.get('min_length', 100)))
    check_publication_year(df, min_year = int(config.get('year_min', 1900)), max_year = int(config.get('year_max', 2024)))
    check_language(df, config)
    check_missing_doi(df)
    df['needs_review'] = (df['abstract_check'] | df['year_check'] | df['language_check'] | df['doi_check'])


def remove_flagged_entries(df, removal_log_df, flag_column, removal_reason, removal_step):
    """
    Remove entries flagged with a specific flag column and log the removal.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing publication metadata.
    removal_log_df : pd.DataFrame
        DataFrame containing the removal log.
    flag_column : str
        The name of the flag column to check for removal.
    removal_reason : str
        The reason for removal to be logged.
    removal_step : str
        The step in the process where removal is occurring.
    
    Returns
    -------
    df : pd.DataFrame
        Updated DataFrame with flagged entries removed.
    removal_log_df : pd.DataFrame
        Updated removal log DataFrame with logged removals.
    """
    # Flags arrive as True/False, 'True'/'False', '1'/'0' or '' depending on earlier steps.
    # (pd.to_numeric turned 'True' into NaN -> 0, so string-typed flags were silently ignored.)
    flag_mask = df[flag_column].apply(is_true)
    df[flag_column] = flag_mask.astype(int)
    
    # Identify indices of rows flagged for removal
    flagged_indices = df[flag_mask].index
    
    # Create a DataFrame of rows to be removed, with reasons for removal
    to_append = df.loc[flagged_indices].assign(reason_for_removal=removal_reason, removal_step=removal_step)
    
    # Concatenate the removal log with the new removals
    removal_log_df = pd.concat([removal_log_df, to_append], ignore_index=True)
    
    # Drop the flagged rows from the original DataFrame
    df.drop(index=flagged_indices, inplace=True)
    
    return df, removal_log_df


def is_true(value):
    """Flags come back from CSV as True/'True'/'1'/1/'' depending on the step."""
    return str(value).strip().lower() in ('true', '1', '1.0')


def current_hollow_mask(df):
    """
    Entries that are STILL hollow.
    hollow_flag is set once at the start (bottom quantile of abstract content) and never
    updated, so it is only trusted if the abstract hasn't gained content since then
    (e.g. from metadata retrieval or a merge).
    """
    flagged = df['hollow_flag'].apply(is_true)
    if 'non_stop_words_density' in df.columns:
        orig_count = pd.to_numeric(df['non_stop_words_density'], errors='coerce').fillna(0)
    else:
        orig_count = pd.Series(0, index=df.index)
    curr_count = pd.Series(count_content_words(df['abstract']), index=df.index)
    
    return flagged & (curr_count <= orig_count)


def review_hollow_entries(df, removal_log_df, config):
    """
    Hollow entries are no longer removed automatically. Two passes:
    1st run: entries that are still hollow go to hollow_review.csv, pre-filled 'R'.
             Nothing is removed.
    2nd run (after you've reviewed it): 'R' rows are removed and logged, 'K' rows are kept,
             and the sheet is renamed *_applied.csv so it isn't applied again.
    """
    review_path = config.get('hollow_review_csv', './data/search_processing/hollow_review.csv')
    
    if op.exists(review_path):
        review = read_csv_utf8(review_path)
        review['update_flag'] = review['update_flag'].fillna('').astype(str).str.strip().str.upper()
        invalid = review[~review['update_flag'].isin(['R', 'K'])]
        if len(invalid) > 0:
            print(f"{len(invalid)} rows in {review_path} are not marked R or K; no hollow entries were removed.")
            print(invalid[['orig_index', 'title', 'update_flag']].to_string())
            return df, removal_log_df
        
        remove_ids = set(review.loc[review['update_flag'] == 'R', 'orig_index'].astype(str))
        mask = df['orig_index'].astype(str).isin(remove_ids)
        to_log = df[mask].assign(reason_for_removal='Hollow Data', removal_step='Final Preprocessing')
        removal_log_df = pd.concat([removal_log_df, to_log], ignore_index=True)
        df = df[~mask].copy()
        
        applied_path = review_path.replace('.csv', '_applied.csv')
        os.replace(review_path, applied_path)
        print(f"Hollow review applied: removed {mask.sum()}, kept {(review['update_flag'] == 'K').sum()}. "
              f"Sheet moved to {applied_path}")
    else:
        mask = current_hollow_mask(df)
        if mask.any():
            cols = [c for c in ['orig_index', 'title', 'authors', 'year', 'journal', 'doi', 'abstract', 'orig_abstract'] if c in df.columns]
            out = df.loc[mask, cols].copy()
            out['update_flag'] = 'R'
            out.to_csv(review_path, index=False)
            print(f"{mask.sum()} entries still have little or no abstract. They are listed in {review_path} "
                  "pre-filled 'R' (remove). Change any to 'K' to keep, then rerun final_qc_preproc.py. "
                  "Nothing hollow has been removed yet.")
        else:
            print("No hollow entries remain.")
    
    return df, removal_log_df



###
#   Start 
###

# Load preprocessed data
config = load_user_config()

# Load preprocessed datas
preprocessed_df, removal_log_df = load_data(config)
review_csv_path = config.get('duplicates_review_csv', './data/search_processing/duplicates_review.csv')

# Load duplicates_review decisions if the file exists.
# The 'Decision' column only exists if duplicate_resolution flagged year/DOI conflicts.
if op.exists(review_csv_path):
    review_df = read_csv_utf8(review_csv_path)

if op.exists(review_csv_path) and 'Decision' in review_df.columns:
    review_df['Decision'] = review_df['Decision'].fillna('').astype(str).str.strip().str.upper()
    # orig_index: int in the review sheet, str in preprocessed_df -> compare as strings
    preproc_ids = set(preprocessed_df['orig_index'].astype(str))
    
    # Process 'R' marked entries for removal (log only rows that are actually removed,
    # so rerunning this script doesn't log them twice)
    removal_logs = []
    indices_to_remove = []
    for _, row in review_df[review_df['Decision'] == 'R'].iterrows():
        if str(row['orig_index']) in preproc_ids:
            row_to_log = row.drop(['Decision']).to_dict()
            row_to_log.update({
                'reason_for_removal': 'Duplicate',
                'removal_step': 'Final Preprocessing'
            })
            removal_logs.append(row_to_log)
            indices_to_remove.append(str(row['orig_index']))
    
    # Remove rows in one operation
    preprocessed_df = preprocessed_df[~preprocessed_df['orig_index'].astype(str).isin(indices_to_remove)]
    
    if removal_logs:
        removal_log_df = pd.concat([removal_log_df, pd.DataFrame(removal_logs)], ignore_index=True)
    
    # Process 'A' marked entries for addition
    preproc_ids = set(preprocessed_df['orig_index'].astype(str))
    additions = []
    for _, row in review_df[review_df['Decision'] == 'A'].iterrows():
        # Ensure the orig_index is not already in preprocessed_df
        if str(row['orig_index']) not in preproc_ids:
            row_to_add = row.drop(['Index', 'Decision'], errors='ignore').to_frame().T
            additions.append(row_to_add)
    
    if additions:
        preprocessed_df = pd.concat([preprocessed_df] + additions, ignore_index=True)

# Hollow data: reviewed by you, not removed automatically (see review_hollow_entries)
preprocessed_df, removal_log_df = review_hollow_entries(preprocessed_df, removal_log_df, config)

# Remove grey data
preprocessed_df, removal_log_df = remove_flagged_entries(
    preprocessed_df, removal_log_df, 
    flag_column='grey_flag', 
    removal_reason='Grey Data', 
    removal_step='Final Preprocessing'
)

# Final quality check and flagging for review
perform_quality_checks(preprocessed_df, config)

# Update data files
backup_and_save(preprocessed_df, removal_log_df, config, extra_backup_suffix='final_qc')

# Reference lists for the citation features in text analysis
if config_bool(config, 'fetch_references', True):
    references_path = config.get('references_file', './data/references.json')
    cache = ApiCache(config.get('api_cache_dir', './data/api_cache'))
    dois = [d for d in preprocessed_df['doi'] if normalize_doi(d)]
    print(f"Collecting reference lists from Crossref for {len(set(dois))} DOIs "
          "(cached; only DOIs not looked up before need a request)...")
    refs, failed = fetch_reference_lists(dois, cache)
    save_references(refs, references_path)
    n_with = sum(1 for r in refs.values() if r)
    print(f"Reference lists saved to {references_path}: {n_with} of {len(refs)} articles found in Crossref have "
          f"references listed. {failed} lookups failed (retried on the next run).")

num_flagged_entries = preprocessed_df.needs_review.sum()

if num_flagged_entries > 0:
    print(f"Final preprocessing complete. {num_flagged_entries} entries flagged for review. Please review flagged preprocessed entries and the removal log.")
else:
    print("Final preprocessing complete. Please review the removal log.")