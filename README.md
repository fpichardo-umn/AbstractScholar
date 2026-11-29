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
  - `cut_k_range` (default `1.5, 3`): the final clusters are the most stable average-linkage cut with between 1.5x and 3x the base number of groups. Raise both numbers for finer clusters, lower them for coarser ones.
- Pre-fill thresholds (step 4)
  - `drop_threshold` (default 0.10): articles whose calibrated P(relevant) is below this are pre-filled D; everything else K. Step 4 prints a table of held-out recall at several thresholds to help you choose.
  - `relevant_threshold` (default 0.5): from this P(relevant) up, the category is Relevant rather than Borderline (both are pre-filled K)

**Citations**
- `fetch_references` (default True) and `references_file` (default `./data/references.json`): `final_qc_preproc.py` saves each article's reference list from Crossref here
- `use_citations` (default True): use the reference lists in clustering and label spreading
- `citation_weight` (default 0.3): share of the clustering runs that cluster by citations instead of text
- `min_citation_coverage` (default 0.2): skip the citation view if fewer than this share of articles have citation links
- `citation_candidates_csv`, `min_candidate_citers` (default 2), `max_candidates` (default 200): settings for `citation_candidates.py`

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
   - Collects each article's reference list from Crossref into `references.json` (used by the citation features in phase 2). It uses the same cached request as `data_retrieval.py`, so articles already looked up there cost nothing; the rest take one request each the first time, then come from the cache.

### Phase 2: Text Analysis (`scripts/text_analysis/`)

Run in this order:

1. `preprocess_abstracts.py`
   - TF-IDF + LSA text preprocessing
2. `cluster_graph.py`
   - Topic clustering. Prints how many of the ensemble's clustering runs were informative; runs where nearly everything is noise or in one cluster are skipped.
   - Each clustering run uses its own number of clusters (0.5x to 2x the base k), so the co-assignment distances reflect structure at several scales.
   - If reference lists exist, about 30% of the runs (`citation_weight`) cluster articles by what they cite: shared references and direct citations. Articles without citation data sit those runs out, so for them only the text runs count. Clusters will differ from runs without citations.
   - Clusters come from average-linkage clustering of the co-assignment distances (evidence accumulation clustering): groups merge only while their members were, on average, clustered together often enough, so one bridging article can't fuse two topics. The cut is the most stable one within `cut_k_range`. In synthetic tests this replaced a method that left about half the articles solo with one that leaves about 5% solo while keeping clusters mostly pure (about 5% of articles in the wrong cluster).
3. `define_clusters.py`
   - Review `text_review_clusters.csv`, marking clusters as Relevant (R), Irrelevant (I), or Borderline (B). Each row shows the cluster's size, top terms, an exemplar title, up to 5 more sample titles (the most central ones, closest first), up to 2 peripheral titles (the least typical members, so a cluster that is impure at the edges doesn't look clean), and a coherence score (merged clusters are scored on the same scale as the others). The script also prints how many articles the clusters on the sheet cover; the rest are predicted by the classifiers in step 4 without your review.
   - Leave a cluster blank to skip it. Anything other than R, I, or B makes step 4 stop and list the cells.
   - If `use_search_query` is on, each AND-block of your query is an inclusion criterion (C1, C2, ...). The sheet has one column per criterion showing the share of the cluster's articles that match its terms. For a cluster you mark I or B, you can type the criteria it fails in the `fails` column (e.g. `3` or `1, 3`). That is optional, but it is what lets step 4 learn each criterion separately; a criterion no cluster is marked as failing is not modelled.
4. `train_article_group.py`
   - Trains the relevance classifier; review `categorized_articles.csv`, marking articles Keep (K) or Drop (D)
   - All models (classifiers, label spreading, weakest criterion) are combined by a small logistic regression with non-negative weights ("stacking"), trained on how well each model predicted held-out clusters. The result, `final_score`, is a calibrated P(relevant). The script prints each model's weight.
   - Pre-filled judgments: articles in clusters you marked R -> K and in clusters you marked I -> D (your own label). All other articles: D only if P(relevant) is below `drop_threshold` (category Irrelevant); otherwise K (Borderline or Relevant). D is pre-filled only when the models are confident, because dropping a relevant paper costs more than reading an irrelevant one. The script prints how many articles were pre-filled from each source.
   - It also prints a table for the held-out R/I clusters: at each candidate threshold, the share of relevant articles kept (recall), the share of irrelevant ones pre-filled D, and a calibration check. Use it to set `drop_threshold`.
   - The sheet's `prefill` and `prefill_source` columns record the original pre-fill; don't edit them (step 5 uses them). Edit `user_judgment` only.
   - The models are trained and calibrated on the clusters you reviewed. Expect to change more of the `classifier` pre-fills than the cluster-label ones, especially for solo articles and articles in clusters that were not on the review sheet.
   - Besides the five classifiers, your cluster labels are spread over a graph of the articles (each linked to the articles step 2 most often clustered it with, plus direct citations). It is validated exactly like the classifiers and the stacker decides its weight, so it only gets a large say if it predicts held-out clusters well.
   - With criteria and `fails` entries, each criterion gets its own model, and the article's weakest criterion is one of the stacker's inputs. The sheet shows the per-criterion probabilities (`C1_prob`, ...) and a `reason` column, e.g. `models: Irrelevant (P relevant 0.06); weakest criterion C3 (cocaine, substance, ...): 0.12`.
   - The printed accuracy/F1 come from cross-validation that holds out whole clusters, i.e. how well the classifiers do on clusters they weren't trained on. That is the situation for the articles you didn't label, so treat these numbers as a guide to how much to trust the pre-filled K/D.
5. `process_user_categorizations.py`
   - Prints how often you changed the pre-fills, overall and by source (cluster label vs classifier), so you know how much to trust them next time
   - Applies your final decisions and writes a new versioned `preprocessed_data_vN.csv`
   - Every row in `categorized_articles.csv` must be marked K or D (lowercase is accepted). If any are blank or mistyped, the script lists them and stops without writing anything.
6. `citation_candidates.py` (optional)
   - Backward snowballing at almost no cost: lists the DOIs your kept articles cite that aren't in your corpus or removal logs, ranked by how many kept articles cite them, and looks the top ones up on Crossref.
   - Writes `citation_candidates.csv` in the Zotero export format. Screen it as its own search **in a separate copy of the project folder** (phase 1 overwrites `preprocessed_data.csv`), and report those records as coming from citation searching. Forward snowballing (articles citing yours) still needs the snowball extra.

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

The sheets `01`–`05` come from an earlier run of the pipeline. A few details differ slightly from what the current scripts write: the column order on `01`/`02`, the extra post-resolution columns on `03`, and on `04` the coherence values (earlier scoring formula) and the missing `Size`, `Sample Titles`, `Peripheral Titles`, criterion and `fails` columns; `05` also lacks the `prefill`, `prefill_source`, `reason` and criterion columns. The scripts read columns by name, so the order does not matter.

## Citation

```
@software{abstract_scholar,
  author = {Pichardo, Felix},
  title = {Abstract Scholar},
  year = {2024},
  url = {https://github.com/fpichardo-umn/AbstractScholar}
}
```
