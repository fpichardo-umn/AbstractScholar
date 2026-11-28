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
- SVD component settings
- Clustering parameters
  - Minimum cluster size
  - Similarity metrics
  - Number of iterations

**Optional Features**
- Search query integration (`use_search_query`, reads `search_query.txt`)
- Pipeline reset options
- Markdown processing
- Snowball search settings (`snowball_known_dois_file`, `citation_ret_output`)

A template configuration file is provided in `examples/user_config.txt` with recommended default values. Most users will only need to modify file paths and language settings.

### Phase 1: Search Processing (`scripts/search_processing/`)

Run in this order:

1. `initialize_preproc.py`
   - Review missing DOIs in `doi_manual_review.csv`, marking entries as Update (U: DOI found), Remove (R: invalid entry), or Grey (G: grey literature)
2. `data_retrieval.py`
   - Review `manual_data_retrieval.csv` and fill in missing information for incomplete entries
3. `duplicate_review.py`
   - Review `duplicates_review.csv`, marking entries as Keep (K: not a duplicate), Remove (R: duplicate to remove), or Merge (M: merge information)
4. `duplicate_resolution.py`
   - Applies your duplicate decisions
5. `final_qc_preproc.py`
   - Quality control checks; review any flagged entries in `preprocessed_data.csv`

### Phase 2: Text Analysis (`scripts/text_analysis/`)

Run in this order:

1. `preprocess_abstracts.py`
   - TF-IDF + LSA text preprocessing
2. `cluster_graph.py`
   - Topic clustering
3. `define_clusters.py`
   - Review `text_review_clusters.csv`, marking clusters as Relevant (R), Irrelevant (I), or Borderline (B)
4. `train_article_group.py`
   - Trains the relevance classifier; review `categorized_articles.csv`, marking articles Keep (K) or Drop (D)
5. `process_user_categorizations.py`
   - Applies your final decisions and writes a new versioned `preprocessed_data_vN.csv`

### Extra: Snowball Search (`scripts/extras/snowball/`)

Optional. Starting from the DOIs you have already processed, this retrieves their references and citing articles and runs them through the same preprocessing and clustering ideas, so you can screen new candidates.

1. `ref_citations_retrieval.py` - pulls references/citations (CrossRef, OpenCitations, Semantic Scholar, Dimensions)
2. `data_retrieval_core.py` - retrieves metadata for the new candidates, skipping DOIs listed in `snowball_known_dois_file`
3. `preprocess_abstracts.py` and `cluster_graph.py` - text preprocessing and clustering of the candidates (requires `tensorly`)

This extra is less polished than the main pipeline; expect to adjust paths in `user_config.txt`.

## Examples

The `examples/` folder contains a sample `user_config.txt` and `search_query.txt`. If sample data has been generated, it also holds `search_results_sample.csv` (a small subset of the input format) and `review_sheets/`, showing what each review CSV looks like once filled in.

## Citation

```
@software{abstract_scholar,
  author = {Pichardo, Felix},
  title = {Abstract Scholar},
  year = {2024},
  url = {https://github.com/fpichardo-umn/AbstractScholar}
}
```
