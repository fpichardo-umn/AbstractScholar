![Project Image](imgs/AbScholar.png)
# Abstract Scholar

A systematic review assistant that combines automated computational methods with structured manual review processes to streamline literature screening. It helps researchers process large volumes of search results by automatically retrieving metadata, identifying duplicates, organizing articles by topic, and suggesting relevance - while maintaining expert oversight through integrated review steps.

## Key Features

- **Smart Data Retrieval**: Automated metadata collection from CrossRef, PubMed, and OpenCitations APIs
- **Intelligent Duplicate Detection**: Combines DOI matching, LSH, and content similarity analysis
- **Topic-Based Organization**: Groups similar articles using LSA and adaptive clustering
- **ML-Assisted Relevance Sorting**: Uses ensemble classification to prioritize articles
- **Structured Review Process**: Clear manual review steps with guided CSV templates
- **Comprehensive Logging**: Tracks all automated decisions and manual reviews
- **Optional Snowball Search** (extra): Follows reference/citation links from your included articles to find candidates your search missed

## Pipeline Overview

### Search Results Processing
**Primary Objective**: Obtain complete metadata and remove duplicates efficiently

- Automated DOI and metadata retrieval from multiple APIs
- Smart duplicate detection using multiple similarity measures
- Manual review integration for uncertain cases
- Comprehensive removal logging

### Text Analysis
**Primary Objective**: Organize articles into concept groups for efficient review

- LSA-based preprocessing to capture semantic relationships
- Adaptive clustering to identify coherent topic groups
- Cluster quality assessment and optional merging
- Manual review of cluster relevance

### Relevance Sorting
**Primary Objective**: Prioritize articles for detailed review

- Uses cluster assignments and ML predictions
- Ensemble classification combining multiple algorithms
- Coherence-based scoring adjustments
- Manual validation of categorizations

## Manual Review Integration

Every automated decision is a pre-filled suggestion that you confirm or override. The pipeline pauses for review at these points:

1. **DOI Review**
   - Review automatically retrieved DOIs
   - Flag grey literature
   - Mark entries for removal/update

2. **Duplicate Resolution**
   - Confirm potential duplicate pairs
   - Choose primary entry for merges
   - Handle special cases

3. **Cluster Review**
   - Evaluate topic coherence
   - Mark cluster relevance
   - Guide ML training

4. **Final Article Review**
   - Validate relevance predictions
   - Make final inclusion decisions
   - Document removal reasons

## Prerequisites

- Zotero citation manager
- Initial dataset exported from Zotero (as CSV) containing:
  - Title
  - Publication Year
  - Journal
  - ISSN
  - Volume
  - Issue
  - Pages
  - Authors
  - Language
  - Abstract
  - DOI
  - Keywords
- Python 3.9+

## Installation

1. Clone the repository:
```bash
git clone https://github.com/fpichardo-umn/AbstractScholar.git
cd AbstractScholar
```

2. Set up a Python virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. Install requirements:
```bash
# Option 1: Using pip directly
pip install -r requirements.txt

# Option 2: Using the installation script (includes NLTK data)
python install_requirements.py
```

Note: The installation script will automatically download required NLTK data. If installing manually, you'll need to run:
```python
import nltk
for resource in ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords']:
    nltk.download(resource)
```

`tensorly` (used only by the snowball extra) is listed at the bottom of `requirements.txt`.

## Project Layout

```
AbstractScholar/
├── user_config.txt          # Pipeline settings (edit this)
├── search_query.txt         # Your original search query (optional, see use_search_query)
├── data/
│   └── search_results.csv   # Your Zotero export goes here
├── scripts/
│   ├── gen_utils_common.py  # Helpers used by both phases (config, CSV reading, API cache)
│   ├── gen_utils_search.py  # Shared helpers for search processing
│   ├── gen_utils_text.py    # Shared helpers for text analysis
│   ├── search_processing/   # Phase 1 scripts
│   ├── text_analysis/       # Phase 2 scripts
│   └── extras/snowball/     # Optional snowball citation search
└── examples/                # Example config, query, and (if generated) sample data and review sheets
```

Pipeline outputs, logs, and backups are written under `data/`.

## Pipeline Usage

### Running the scripts

Scripts import each other as `scripts.<module>`, so they must be run **with the project root as the working directory**.

- **Spyder / IPython (recommended):** set the working directory to the project root, open a script, and run it (F5), or use `%run scripts/search_processing/initialize_preproc.py`.
- **Terminal:** from the project root, run `python -m scripts.search_processing.initialize_preproc` (same pattern for the other scripts). If a script complains it can't find `scripts`, you are not in the project root.

### Configuration

Edit `user_config.txt` (plain text, `key: value` per line) to configure key aspects of the pipeline:

**File Paths**
- Input/output locations for search results, preprocessed data, and review files
- Log file locations
- Backup and temporary file locations

**Data Processing**
- Language settings (e.g., "english, spanish")
- Publication year range
- Abstract length limits
- Custom stopwords for text analysis

**Similarity Detection**
- Title/author matching thresholds
- LSH parameters for duplicate detection
- Merge thresholds for similar entries

**Text Analysis**
- N-gram range for text processing
- Document frequency limits
- `max_svd_components` (default 500): upper limit on LSA components. Components explaining at least 0.1% of the variance are kept, up to this limit; the script says so if the limit was what decided the count.
- Clustering parameters
  - `num_groupings_small` / `num_groupings_large`: ensemble rounds for fewer / at least 500 articles
  - `k_n_init` (default 10): k-means restarts per ensemble run
  - `group_iterations`, `kmeans_init`, `kmeans_sim`: choice of the base number of clusters

**Optional Features**
- Search query integration (`use_search_query`, reads `search_query.txt`): articles the classifier scores as Irrelevant, but whose title/journal/abstract/keywords satisfy the full boolean query (every AND-block matched by at least one OR-term, `*` wildcards supported), are pre-filled K instead of D
- Pipeline reset options (`reset_for_pipeline`)
- Markdown processing
- `random_seed` (default 42): seeds the clustering so rerunning on the same data gives the same clusters, which keeps a finished cluster review valid
- `hollow_review_csv`: where the hollow-entry review sheet is written
- `api_cache_dir` (default `./data/api_cache`): successful Crossref/PubMed/OpenCitations responses are saved here, so rerunning `initialize_preproc.py` or `data_retrieval.py` (or recovering from a crash) doesn't repeat the requests. Delete the folder to force fresh lookups.
- Snowball search settings (`snowball_known_dois_file`, `citation_ret_output`)

True/false settings (`overwrite`, `markdown`, `use_search_query`, `reset_for_pipeline`) accept `True`/`False`, `yes`/`no`, or `1`/`0`. Lines starting with `#` are comments.

A template configuration file is provided in `examples/user_config.txt` with recommended default values. Most users will only need to modify file paths and language settings.

### Phase 1: Search Processing (`scripts/search_processing/`)

Run in this order:

1. `initialize_preproc.py`
   - Looks up missing DOIs on Crossref (this makes the step slow on large sets). Articles it matched are listed in `doi_manual_review.csv` pre-filled `U` with the DOI shown; confirm them, or clear the DOI cell if the match is wrong. Articles it could not match have a blank flag.
   - Review `doi_manual_review.csv`, marking entries as Update (U: DOI found), Remove (R: invalid entry), or Grey (G: grey literature)
2. `data_retrieval.py`
   - Review `manual_data_retrieval.csv` and fill in missing information for incomplete entries
3. `duplicate_review.py`
   - Review `duplicates_review.csv`, marking entries as Keep (K: not a duplicate), Remove (R: duplicate to remove), or Merge (M: merge information)
4. `duplicate_resolution.py`
   - Applies your duplicate decisions
5. `final_qc_preproc.py`
   - Applies any year/DOI decisions from the duplicate-resolution sheet (the `Decision` column: R remove, A add)
   - Entries flagged as hollow (very little abstract content, and none recovered since) are **not removed on the first run**. They are written to `hollow_review.csv` pre-filled `R`. Change any you want to keep to `K`, then run `final_qc_preproc.py` again to apply it. Every row must be R or K, otherwise nothing is removed. The sheet is then renamed `hollow_review_applied.csv`.
   - Removes grey literature, then flags remaining quality issues (short abstract, year out of range, language, missing DOI) in the `needs_review` column of `preprocessed_data.csv`

### Phase 2: Text Analysis (`scripts/text_analysis/`)

Run in this order:

1. `preprocess_abstracts.py`
   - TF-IDF + LSA text preprocessing
2. `cluster_graph.py`
   - Topic clustering. Prints how many of the ensemble's clustering runs were informative; runs where nearly everything is noise or in one cluster are skipped.
3. `define_clusters.py`
   - Review `text_review_clusters.csv`, marking clusters as Relevant (R), Irrelevant (I), or Borderline (B). Each row shows the cluster's size, top terms, an exemplar title, up to 5 more sample titles, and a coherence score (merged clusters are scored on the same scale as the others).
4. `train_article_group.py`
   - Trains the relevance classifier; review `categorized_articles.csv`, marking articles Keep (K) or Drop (D)
   - Pre-filled judgments: Relevant -> K, Irrelevant -> D, Borderline -> K if the classifiers rate Relevant at least as likely as Irrelevant, otherwise D (the script prints how many Borderline articles got K)
   - The printed accuracy/F1 come from cross-validation that holds out whole clusters, i.e. how well the classifiers do on clusters they weren't trained on. That is the situation for the articles you didn't label, so treat these numbers as a guide to how much to trust the pre-filled K/D.
5. `process_user_categorizations.py`
   - Applies your final decisions and writes a new versioned `preprocessed_data_vN.csv`
   - Every row in `categorized_articles.csv` must be marked K or D (lowercase is accepted). If any are blank or mistyped, the script lists them and stops without writing anything.

### Extra: Snowball Search (`scripts/extras/snowball/`)

Optional. Starting from the DOIs you have already processed, this retrieves their references and citing articles and runs them through the same preprocessing and clustering ideas, so you can screen new candidates.

1. `ref_citations_retrieval.py` - pulls references/citations (CrossRef, OpenCitations, Semantic Scholar, Dimensions)
2. `data_retrieval_core.py` - retrieves metadata for the new candidates, skipping DOIs listed in `snowball_known_dois_file`
3. `preprocess_abstracts.py` and `cluster_graph.py` - text preprocessing and clustering of the candidates (requires `tensorly`)

This extra is less polished than the main pipeline; expect to adjust paths in `user_config.txt`.

## Examples

The `examples/` folder contains:

- `user_config.txt` and `search_query.txt`: a template configuration and the search query used for the Iowa Gambling Task review
- `search_results_sample.csv`: 400 rows in the Zotero export format, for trying the pipeline end to end
- `review_sheets/`: pared-down examples of each review file with decisions filled in
  - `01_doi_manual_review.csv`: DOI review (U / G / R)
  - `02_manual_data_retrieval.csv`: missing-metadata review
  - `03_duplicates_review.csv`: whole duplicate groups with R / K / M decisions and a `flag_note`
  - `04_text_review_clusters.csv`: cluster review (R / I / B)
  - `05_categorized_articles.csv`: final K / D review, with the classifier's `final_score` and `category`
  - `06_hollow_review.csv`: hollow-entry review as first written (pre-filled R)

The sheets `01`–`05` come from an earlier run of the pipeline. A few details differ slightly from what the current scripts write: the column order on `01`/`02`, the extra post-resolution columns on `03`, and on `04` the coherence values (earlier scoring formula) and the missing `Size` and `Sample Titles` columns. The scripts read columns by name, so the order does not matter.

## Citation

```
@software{abstract_scholar,
  author = {Pichardo, Felix},
  title = {Abstract Scholar},
  year = {2024},
  url = {https://github.com/fpichardo-umn/AbstractScholar}
}
```
