#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helpers shared by both phases (search processing and text analysis).

gen_utils_search.py and gen_utils_text.py both import everything from here, so scripts
keep using `from scripts.gen_utils_search import *` / `from scripts.gen_utils_text import *`
exactly as before. (These functions used to be copied into both files, so every fix
had to be made twice.)

@author: Felix Pichardo
"""

import os
import json
import hashlib
import pandas as pd


def load_user_config(config_file='user_config.txt'):
    """
    Read 'key: value' lines. Blank lines and lines starting with '#' are skipped.
    Only the first ':' separates key from value, so values may contain ':' (e.g. C:\\paths).
    All values are returned as strings; use config_bool() for true/false settings.
    """
    config = {}
    with open(config_file, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('#') or ':' not in line:
                continue
            key, value = line.split(':', 1)
            config[key.strip()] = value.strip()
    return config


def config_bool(config, key, default=False):
    """
    Read a true/false setting. Config values are strings, and the string 'False'
    is truthy in Python, so `if config.get(key)` was always True when the key existed.
    """
    value = config.get(key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', 't', 'yes', 'y', '1')


def config_list(config, key, default=''):
    """Comma-separated setting -> list of stripped, lowercased items ('english, spanish' -> ['english', 'spanish'])."""
    return [item.strip().lower() for item in str(config.get(key, default)).split(',') if item.strip()]


def read_csv_utf8(path, **kwargs):
    """
    Read a CSV as UTF-8 (what pandas writes by default), falling back to latin1 only if
    the file isn't valid UTF-8 (e.g. a sheet saved from Excel, or files from older versions
    of this pipeline). Reading UTF-8 files as latin1 garbled accented characters.
    """
    try:
        return pd.read_csv(path, encoding='utf-8', **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='latin1', **kwargs)


def replace_nulls(df, columns):
    """Replace null values with empty strings in specified columns"""
    for col in columns:
        df[col] = df[col].fillna('')
    return df


def count_content_words(texts, language='english'):
    """
    Number of non-stopword tokens in each text (used to find 'hollow' entries).
    Loads the stopword list and tokenizer once for all texts.
    """
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    stop_words = set(stopwords.words(language))
    return [sum(1 for word in word_tokenize(str(text)) if word.lower() not in stop_words) for text in texts]


class ApiCache:
    """
    Remembers API responses on disk, keyed by URL, so rerunning a step (or a crash halfway
    through) doesn't repeat thousands of Crossref/PubMed/OpenCitations requests.

    Only successful responses (HTTP 200) are cached; failures are retried on the next run.
    Delete the cache folder to force fresh lookups.

    Usage:
        cache = ApiCache(config.get('api_cache_dir', './data/api_cache'))
        status, text = cache.get(url, logger)
    """

    def __init__(self, cache_dir='./data/api_cache', timeout=30):
        self.cache_dir = cache_dir
        self.timeout = timeout
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, url):
        # One small file per URL; the file name is a hash of the URL
        return os.path.join(self.cache_dir, hashlib.sha1(url.encode('utf-8')).hexdigest() + '.json')

    def get(self, url, logger=None):
        """Return (status_code, response_text). status_code is None if the request itself failed."""
        import requests
        path = self._path(url)
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return 200, json.load(f)['text']

        try:
            response = requests.get(url, timeout=self.timeout)
        except requests.RequestException as e:
            if logger:
                logger.info(f"Request error for {url}: {e}")
            return None, ''

        if response.status_code == 200:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({'url': url, 'text': response.text}, f)
        return response.status_code, response.text

    def get_json(self, url, logger=None):
        """Like get(), but parses the body as JSON. Returns (status_code, data or None)."""
        status, text = self.get(url, logger)
        if status != 200:
            return status, None
        try:
            return status, json.loads(text)
        except ValueError:
            return status, None


def normalize_doi(doi):
    """'https://doi.org/10.1000/AbC ' -> '10.1000/abc' (DOIs are case-insensitive)."""
    doi = str(doi if doi is not None else '').strip().lower()
    for prefix in ('https://doi.org/', 'http://doi.org/', 'https://dx.doi.org/', 'http://dx.doi.org/', 'doi:'):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return '' if doi in ('', 'nan', 'none') else doi.strip()


def fetch_reference_lists(dois, cache, logger=None, progress_every=200):
    """
    Reference lists from Crossref: {normalized DOI: [normalized DOIs it cites]}.

    Uses exactly the URL data_retrieval.py uses (https://api.crossref.org/works/{doi}), so any
    article already looked up there comes from the API cache rather than a new request.
    DOIs whose lookup failed are left out; failures aren't cached, so they're retried next run.
    (OpenCitations isn't queried: its index of references is built largely from Crossref's.)

    Returns:
        (dict, number of failed lookups)
    """
    unique = list(dict.fromkeys(str(d).strip() for d in dois if normalize_doi(d)))
    refs, failed = {}, 0
    for i, doi in enumerate(unique, 1):
        status, data = cache.get_json(f"https://api.crossref.org/works/{doi}", logger)
        if status == 200 and data:
            cited = {normalize_doi(r.get('DOI')) for r in data.get('message', {}).get('reference', [])}
            refs[normalize_doi(doi)] = sorted(d for d in cited if d)
        else:
            failed += 1
        if i % progress_every == 0:
            print(f"  reference lists: {i}/{len(unique)} DOIs checked")
    return refs, failed


def save_references(refs, path):
    """Write the reference lists as JSON."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(refs, f)


def load_references(config):
    """Reference lists written by final_qc_preproc.py, or None if there are none (or use_citations is off)."""
    if not config_bool(config, 'use_citations', True):
        return None
    path = config.get('references_file', './data/references.json')
    if not os.path.exists(path):
        print(f"No reference lists found at {path} (final_qc_preproc.py writes them); citation features are skipped.")
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
