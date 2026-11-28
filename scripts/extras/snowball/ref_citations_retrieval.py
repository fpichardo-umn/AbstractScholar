#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 0


Created on Fri Aug 09 2024

@author: Felix Pichardo
"""

import sys
import os
import os.path as op

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *

import requests
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_crossref_data(doi):
    url = f"https://api.crossref.org/works/{doi}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()['message']
        return {
            'references': [ref.get('DOI', '') for ref in data.get('reference', []) if ref.get('DOI')],
            'citation_count': data.get('is-referenced-by-count', 0)
        }
    return {'references': [], 'citation_count': 0}

def get_occ_data(doi):
    ref_url = f"https://opencitations.net/index/coci/api/v1/references/{doi}"
    cit_url = f"https://opencitations.net/index/coci/api/v1/citations/{doi}"
    ref_response = requests.get(ref_url)
    cit_response = requests.get(cit_url)
    references = [item['cited'] for item in ref_response.json()] if ref_response.status_code == 200 else []
    citations = [item['citing'] for item in cit_response.json()] if cit_response.status_code == 200 else []
    return {'references': references, 'citations': citations}

def get_semantic_scholar_data(doi):
    url = f"https://api.semanticscholar.org/v1/paper/{doi}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return {
            'references': [ref['doi'] for ref in data.get('references', []) if ref.get('doi')],
            'citations': [cit['doi'] for cit in data.get('citations', []) if cit.get('doi')],
            'citation_count': data.get('numCitedBy', 0)
        }
    return {'references': [], 'citations': [], 'citation_count': 0}

def get_dimensions_data(doi):
    url = f"https://metrics-api.dimensions.ai/doi/{doi}"
    response = requests.get(url)
    if response.status_code == 200:
        return {'citation_count': response.json().get('times_cited', 0)}
    return {'citation_count': 0}

def analyze_citations(doi):
    crossref_data = get_crossref_data(doi)
    occ_data = get_occ_data(doi)
    semantic_scholar_data = get_semantic_scholar_data(doi)
    dimensions_data = get_dimensions_data(doi)

    # Aggregate unique references and citations
    unique_references = set(crossref_data['references'] + occ_data['references'] + semantic_scholar_data['references'])
    unique_citations = set(occ_data['citations'] + semantic_scholar_data['citations'])

    # Get the maximum citation count
    max_citation_count = max(
        crossref_data['citation_count'],
        len(occ_data['citations']),
        semantic_scholar_data['citation_count'],
        dimensions_data['citation_count']
    )

    # Calculate missing citations
    missing_citations = max_citation_count - len(unique_citations)

    return {
        'doi': doi,
        'unique_references': list(unique_references),
        'unique_citations': list(unique_citations),
        'reference_count': len(unique_references),
        'citation_count': len(unique_citations),
        'max_citation_count': max_citation_count,
        'missing_citations': missing_citations,
        'citation_counts': {
            'crossref': crossref_data['citation_count'],
            'occ': len(occ_data['citations']),
            'semantic_scholar': semantic_scholar_data['citation_count'],
            'dimensions': dimensions_data['citation_count']
        }
    }

def analyze_multiple_dois(dois):
    results = []
    for doi in dois:
        print(f"Analyzing DOI: {doi}")
        results.append(analyze_citations(doi))
    return results



###
#   Start 
###

# Load core data
config = load_user_config()
data = load_data(config)

idx_list = np.loadtxt(config.get('extract_idx_file', './data/extract_idx.txt'), dtype=str)

core_data = data.loc[idx_list]

# Filter out rows with empty DOIs
core_data_with_doi = core_data[core_data['doi'].notna() & (core_data['doi'] != '')]

# Analyze citations for each DOI
results = []
with ThreadPoolExecutor(max_workers=2) as executor:
    future_to_doi = {executor.submit(analyze_citations, row['doi']): row for _, row in core_data_with_doi.iterrows()}
    for future in as_completed(future_to_doi):
        doi = future_to_doi[future]['doi']
        try:
            result = future.result()
            results.append(result)
            print(f"Processed DOI: {doi}")
        except Exception as exc:
            print(f'{doi} generated an exception: {exc}')

# Create a DataFrame from the results
results_df = pd.DataFrame(results)

# Merge results with core_data
merged_data = pd.merge(core_data, results_df, on='doi', how='left')

# Save the results
output_path = config.get('citation_analysis_output', './data/search_core/citation_analysis_results.csv')
merged_data.to_csv(output_path, index=False)

