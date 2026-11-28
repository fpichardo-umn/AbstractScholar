#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 02

Created on Tue Apr  2 16:26:33 2024

@author: Felix Pichardo
"""

import sys
import os
import os.path as op

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_search import *

import requests
from bs4 import BeautifulSoup


def query_crossref(doi, logger):
    logger.info(f"Querying Crossref for DOI: {doi}")
    crossref_url = f"https://api.crossref.org/works/{doi}"
    response = requests.get(crossref_url)
    if response.status_code == 200:
        logger.info("Crossref metadata retrieved successfully.")
        return response.json()['message']
    else:
        logger.error(f"Crossref query failed with status code {response.status_code}.")
    return {}

def query_pubmed(doi, logger):
    logger.info(f"Querying PubMed for DOI: {doi}")
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    search_url = f"{base_url}/esearch.fcgi?db=pubmed&term={doi}[DOI]&retmode=json"
    search_response = requests.get(search_url)
    if search_response.status_code != 200:
        logger.error(f"PubMed search query failed with status code {search_response.status_code}.")
        return {}
    search_data = search_response.json()
    pmid_list = search_data.get("esearchresult", {}).get("idlist", [])
    if not pmid_list:
        logger.info("No PMID found for given DOI.")
        return {}
    pmid = pmid_list[0]
    fetch_url = f"{base_url}/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
    fetch_response = requests.get(fetch_url)
    if fetch_response.status_code != 200:
        logger.error(f"PubMed fetch query failed with status code {fetch_response.status_code}.")
        return {}
    soup = BeautifulSoup(fetch_response.content, 'lxml')
    logger.info("PubMed metadata retrieved successfully.")
    return soup

def query_occ(doi, logger):
    logger.info(f"Querying OpenCitations for DOI: {doi}")
    occ_url = f"https://opencitations.net/index/coci/api/v1/metadata/{doi}"
    response = requests.get(occ_url)
    if response.status_code == 200:
        logger.info("OpenCitations metadata retrieved successfully.")
        return response.json()[0] if response.json() else {}
    logger.error(f"OpenCitations query failed with status code {response.status_code}.")
    return {}

def format_author_crossref(author):
    if isinstance(author, dict):
        family = author.get('family', '')
        given = author.get('given', '')
        if given:
            initials = ''.join(part[0] for part in given.replace('.', '').split() if part)
            return f"{family}, {initials}" if family else initials
        return family or 'Unknown'
    return author.get('name', 'Unknown') if isinstance(author, dict) else str(author)

def format_occ_authors(authors_str):
    if not isinstance(authors_str, str):
        return ''
    authors = authors_str.split('; ')
    formatted_authors = []
    for author in authors:
        clean_author = re.sub(r'(?:^|\s)[\d\-]+$', '', author).strip()
        parts = clean_author.rsplit(', ', 1)
        if len(parts) == 2:
            last_name, initials = parts
            if initials:
                formatted_author = f"{last_name}, {initials[0]}"
            else:
                formatted_author = last_name
        else:
            space_index = clean_author.find(' ')
            if space_index != -1 and space_index + 1 < len(clean_author):
                formatted_author = f"{clean_author[:space_index]}, {clean_author[space_index+1].upper()}"
            else:
                formatted_author = clean_author
        formatted_authors.append(formatted_author)
    return '; '.join(formatted_authors)

def extract_or_return(value):
    return value[0] if isinstance(value, list) and len(value) > 0 else value

def get_metadata(doi):
    metadata = {}
    
    # Query Crossref
    crossref_data = query_crossref(doi, logger)
    if crossref_data:
        metadata.update(extract_metadata_crossref(crossref_data))
    
    # If any field is missing or empty, query PubMed
    if any(not metadata.get(field) for field in ['title', 'abstract', 'authors', 'year']):
        pubmed_data = query_pubmed(doi, logger)
        if pubmed_data:
            pubmed_metadata = extract_metadata_pubmed(pubmed_data)
            for field in ['title', 'abstract', 'authors', 'year']:
                if not metadata.get(field):
                    metadata[field] = pubmed_metadata.get(field)
    
    # If any field is still missing or empty, query OpenCitations
    if any(not metadata.get(field) for field in ['title', 'abstract', 'authors', 'year']):
        occ_data = query_occ(doi, logger)
        if occ_data:
            occ_metadata = extract_metadata_occ(occ_data)
            for field in ['title', 'abstract', 'authors', 'year']:
                if not metadata.get(field):
                    metadata[field] = occ_metadata.get(field)
    
    return metadata if any(metadata.values()) else None

def extract_metadata_crossref(metadata):
    return {
        'title': extract_or_return(metadata.get('title', '')),
        'abstract': extract_or_return(metadata.get('abstract', '')),
        'authors': '; '.join(filter(None, [format_author_crossref(a) for a in metadata.get('author', [])])),
        'year': (metadata.get('published-print', {}).get('date-parts', [[None]])[0] or 
                 metadata.get('published-online', {}).get('date-parts', [[None]])[0] or 
                 [None])[0]
    }

def extract_metadata_pubmed(xml_obj):
    return {
        'title': xml_obj.find('articletitle').text if xml_obj.find('articletitle') else '',
        'abstract': xml_obj.find('abstract').text if xml_obj.find('abstract') else '',
        'authors': '; '.join([f"{ln.text}, {i.text[0] if i.text else ''}" for ln, i in zip(xml_obj.find_all('lastname'), xml_obj.find_all('initials'))]),
        'year': xml_obj.find('pubdate').find('year').text if xml_obj.find('pubdate') and xml_obj.find('pubdate').find('year') else ''
    }

def extract_metadata_occ(metadata):
    return {
        'title': extract_or_return(metadata.get('title', '')),
        'abstract': extract_or_return(metadata.get('abstract', '')),
        'authors': format_occ_authors(metadata.get('author', '')),
        'year': metadata.get('year', '').split('-')[0] if metadata.get('year') else ''
    }



###
#   Start 
###

# Load citation and core data
config = load_user_config()
data = load_data(config)

idx_list = np.loadtxt(config.get('extract_idx_file', './data/extract_idx.txt'), dtype=str)
core_data = data.loc[idx_list]

citation_path = config.get('citation_analysis_output', './data/citation_analysis_results.csv')
citation_data = pd.read_csv(citation_path)

# DOIs already in the main search results (skipped during snowball retrieval)
known_dois_path = config.get('snowball_known_dois_file', './data/backup/preprocessed_backup_auto_data_ret.csv')
orig_data = pd.read_csv(known_dois_path)

relevant_columns = ['doi', 'title', 'abstract', 'authors', 'year']

# Retrieve missing data for citations
citations = citation_data.unique_citations

all_citations = []
for citation in citations:
    all_citations.extend(citation.replace("'", '').replace('[', '').replace(']', '').replace(" ", '').split(','))
all_citations = list(set(all_citations))

# Retrieve missing data for references
references = citation_data.unique_references

all_refs = []
for ref in references:
    all_refs.extend(ref.replace("'", '').replace('[', '').replace(']', '').replace(" ", '').split(','))
all_refs = list(set(all_refs))

all_dois = list(set(all_citations + all_refs))


# Set up logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(message)s'))
logger.addHandler(handler)


# Retrieve metadata for each unique DOI
original_dois = orig_data.doi.tolist()
doi_metadata = {}
for doi in all_dois:
    if doi in original_dois:
        continue
    
    metadata = get_metadata(doi)
    if metadata:
        doi_metadata[doi] = metadata
    else:
        logger.info(f"Could not retrieve metadata for DOI: {doi}")

no_result = {col: '' for col in relevant_columns[1:]}
missing_dois = [doi for doi in all_dois if doi not in doi_metadata.keys()]

for doi in missing_dois:
    doi_metadata[doi] = no_result

# Create a DataFrame with the retrieved metadata
metadata_df = pd.DataFrame.from_dict(doi_metadata, orient='index')
metadata_df.index.name = 'doi'
metadata_df.reset_index(inplace=True)

# Merge metadata with core data
merged_data = pd.concat([core_data[relevant_columns], metadata_df])

# Save the results
output_path = config.get('citation_ret_output', './data/search_core/citation_retrieval.csv')
merged_data.to_csv(output_path, index=False)
