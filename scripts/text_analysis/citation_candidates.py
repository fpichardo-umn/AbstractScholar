# -*- coding: utf-8 -*-
"""
STEP 06 (optional): Citation Candidates

Backward snowballing from the reference lists collected in phase 1 (final_qc_preproc.py).
Run after process_user_categorizations.py.

1. Takes the articles you kept (K) in categorized_articles.csv.
2. Counts the DOIs they cite that are NOT already in your corpus or in either removal log
   (so nothing you already screened comes back).
3. Ranks those DOIs by how many of your kept articles cite them (ties: by how many corpus
   articles cite them) and keeps those cited by at least min_candidate_citers kept articles.
4. Looks up the top max_candidates on Crossref (cached) and writes them in the Zotero export
   format (citation_candidates_csv), tagged 'Candidate Source: citation'.

The sheet has the same columns phase 1 reads from a Zotero export, so you can screen the
candidates as their own small search, IN A SEPARATE COPY OF THE PROJECT FOLDER (phase 1
rewrites data/preprocessed_data.csv and the removal log, so running it here would replace
your main corpus). Put the sheet in that copy as data/search_results.csv and run phase 1
and 2 there. Extra columns are ignored by phase 1.
Report them separately from your database search (PRISMA: 'records identified from other
methods / citation searching').

Forward snowballing (articles that cite yours) still needs the snowball extra.

Configuration entries:
   - references_file (default ./data/references.json)
   - categorized_data_file
   - removal_log_path, removal_log_file
   - citation_candidates_csv (default ./data/text_analysis/citation_candidates.csv)
   - min_candidate_citers (default 2)
   - max_candidates (default 200)

@author: Felix Pichardo
"""

import sys
import os
import os.path as op
import re
from collections import Counter

# Add the 'scripts' subdirectory to the Python path
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *


ZOTERO_COLUMNS = ['Title', 'Publication Year', 'Publication Title', 'ISSN', 'Volume', 'Issue', 'Pages',
                  'Author', 'Language', 'Abstract Note', 'DOI', 'Manual Tags']


def rank_candidates(refs_by_doi, kept_dois, corpus_dois, excluded_dois, min_citers=2):
    """
    DOIs cited by your kept articles that aren't in your corpus or removal logs, ranked by how many
    kept articles cite them (then by how many corpus articles do).
    Returns a list of (doi, n_kept_citing, n_corpus_citing).
    """
    kept_counts, corpus_counts = Counter(), Counter()
    for doi in corpus_dois:
        refs = set(refs_by_doi.get(doi) or [])
        corpus_counts.update(refs)
        if doi in kept_dois:
            kept_counts.update(refs)
    candidates = [(doi, n, corpus_counts[doi]) for doi, n in kept_counts.items()
                  if n >= min_citers and doi not in excluded_dois]
    return sorted(candidates, key=lambda x: (-x[1], -x[2], x[0]))


def crossref_to_zotero_row(message):
    """Crossref work record -> a row with the Zotero export column names phase 1 reads."""
    def first(field):
        value = message.get(field) or ['']
        return value[0] if isinstance(value, list) else value
    def year():
        for key in ('published-print', 'published-online', 'issued'):
            parts = message.get(key, {}).get('date-parts', [[None]])
            if parts and parts[0] and parts[0][0]:
                return parts[0][0]
        return ''
    authors = []
    for a in message.get('author', []):
        if 'family' in a:
            initials = ''.join(p[0] for p in a.get('given', '').replace('.', ' ').replace('-', ' ').split() if p)
            authors.append(f"{a['family']}, {initials}".strip().rstrip(','))
        elif a.get('name'):
            authors.append(a['name'])
    abstract = re.sub(r'<[^>]+>', ' ', message.get('abstract', '') or '')  # Crossref abstracts are JATS XML
    language = {'en': 'English', 'es': 'Spanish'}.get(message.get('language', ''), message.get('language', ''))
    return {
        'Title': first('title'),
        'Publication Year': year(),
        'Publication Title': first('container-title'),
        'ISSN': '; '.join(message.get('ISSN', [])),
        'Volume': message.get('volume', ''),
        'Issue': message.get('issue', ''),
        'Pages': message.get('page', ''),
        'Author': '; '.join(authors),
        'Language': language,
        'Abstract Note': ' '.join(abstract.split()),
        'DOI': message.get('DOI', ''),
        'Manual Tags': '; '.join(message.get('subject', [])),
    }


def dois_in_file(path):
    """Normalized DOIs in a CSV with a 'doi' column (empty set if the file or column is missing)."""
    if not op.exists(path):
        return set()
    df = read_csv_utf8(path)
    if 'doi' not in df.columns:
        return set()
    return {normalize_doi(d) for d in df['doi']} - {''}



####
##    START
####

config = load_user_config()

refs_by_doi = load_references(config)
if refs_by_doi is None:
    print("No reference lists: run final_qc_preproc.py with fetch_references on first.")
    sys.exit(1)

categorized_file = normalize_path(config.get('categorized_data_file', './data/text_analysis/categorized_articles.csv'))
if not op.exists(categorized_file):
    print(f"{categorized_file} not found: run steps 04 and 05 first.")
    sys.exit(1)
sheet = read_csv_utf8(categorized_file)
judgments = sheet['user_judgment'].fillna('').astype(str).str.strip().str.upper()

corpus_dois = {normalize_doi(d) for d in sheet['doi']} - {''}
kept_dois = {normalize_doi(d) for d, j in zip(sheet['doi'], judgments) if j == 'K'} - {''}

# Everything already screened, in the corpus or removed at any step, is never suggested again
excluded = set(corpus_dois)
excluded |= dois_in_file(normalize_path(config.get('removal_log_path', './data/search_processing/removal_log.csv')))
excluded |= dois_in_file(normalize_path(config.get('removal_log_file', './data/text_removal_log.csv')))
excluded |= dois_in_file(normalize_path(config.get('preprocessed_file_path', './data/preprocessed_data.csv')))

n_kept_with_refs = sum(1 for d in kept_dois if refs_by_doi.get(d))
print(f"{len(kept_dois)} kept articles with a DOI; {n_kept_with_refs} have reference lists.")

min_citers = int(config.get('min_candidate_citers', 2))
max_candidates = int(config.get('max_candidates', 200))
candidates = rank_candidates(refs_by_doi, kept_dois, corpus_dois, excluded, min_citers)
print(f"{len(candidates)} DOIs not in your corpus are cited by at least {min_citers} kept articles; "
      f"looking up the top {min(len(candidates), max_candidates)} on Crossref (cached)...")

cache = ApiCache(config.get('api_cache_dir', './data/api_cache'))
rows = []
for doi, n_kept, n_corpus in candidates[:max_candidates]:
    status, data = cache.get_json(f"https://api.crossref.org/works/{doi}")
    row = crossref_to_zotero_row(data.get('message', {})) if (status == 200 and data) else {}
    row = {col: row.get(col, '') for col in ZOTERO_COLUMNS}
    row['DOI'] = row['DOI'] or doi
    row['Candidate Source'] = 'citation'
    row['Kept Articles Citing'] = n_kept
    row['Corpus Articles Citing'] = n_corpus
    rows.append(row)

output_file = normalize_path(config.get('citation_candidates_csv', './data/text_analysis/citation_candidates.csv'))
os.makedirs(op.dirname(output_file) or '.', exist_ok=True)
pd.DataFrame(rows, columns=ZOTERO_COLUMNS + ['Candidate Source', 'Kept Articles Citing', 'Corpus Articles Citing']) \
    .to_csv(output_file, index=False)

n_no_title = sum(1 for r in rows if not r['Title'])
print(f"Wrote {len(rows)} candidates to {output_file}" +
      (f" ({n_no_title} not found on Crossref: DOI only)." if n_no_title else "."))
print("Screen them as their own search in a SEPARATE COPY of the project folder (phase 1 would overwrite "
      "this folder's preprocessed_data.csv): put the sheet there as data/search_results.csv and run phase 1 "
      "and 2. Report them as records from citation searching.")
