# -*- coding: utf-8 -*-

"""
STEP 01: Preprocess Abstracts

This script is designed to preprocess a collection of scientific article abstracts to prepare them for use in topic modeling. Specifically, it applies several text preprocessing techniques, including text cleaning, tokenization, stopword removal, lemmatization, and TF-IDF vectorization, before performing singular value decomposition (SVD) to extract the most important concepts or topics from the data.

Configuration parameters (defined in the user configuration file):
- ngram_range: Tuple specifying the minimum and maximum n-gram size to include in the analysis (default: (1, 4)).
- max_doc_freq: Float specifying the maximum document frequency for a term to be included in the analysis (default: 0.5).
- max_svd_components: Upper limit on the number of LSA components (topics). Components explaining
  at least 0.1% of the variance are kept, up to this limit (default: 500).
- custom_stopwords: List of words/terms to ignore during the analysis (default includes 'al' and 'et').
- preprocess_pickle: Path to save the preprocessed data (default: './data/text_analysis/preprocessed_abstracts.pickle').

The script will save the resulting data (including the SVD results, the transformed document-term matrix, and the TF-IDF terms) to a file called 'preprocessed_abstracts.pickle'.

Created on Fri Feb 23 02:16:48 2018

@author: Felix Pichardo
"""

import sys
import os
import os.path as op

# Add the 'scripts' subdirectory to the Python path
# This imports utility and basic modules functions from the 'scripts' directory
scripts_dir = op.join(os.getcwd(), 'scripts')
sys.path.append(scripts_dir)
from scripts.gen_utils_text import *

# Script specific imports
from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import Normalizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


def remove_punc(text):
    """Remove punctuation from text data"""

    for punc in string.punctuation.replace('-', '').replace('.', ''):
        text = text.replace(punc, ' ')

    text = re.sub(r'[^\x00-\x7f]',r'', text)

    return re.sub(r'([^\d])\.([^\d])', r'\1\2', text)


def clean_nums(text):
    """Clean the numbers from the given text"""
    return re.sub(r'(^|\s)\d+(\s|$)', r' ', text)


def clean_text(txt):
    """Clean text data by removing non-printable characters and converting to ASCII"""
    
    non_printable_chars = ['\n', '\t', '‐']
    for to_remove in non_printable_chars:
        txt = txt.replace(to_remove, ' ')

    txt = ' '.join(txt.split())

    # (This used to go through str(bytes)[2:-2], which cut off the last character)
    return txt.encode('ascii', 'ignore').decode('ascii').strip()


def clean_column(column):
    """
    Clean the given column by performing the following steps:
    1. Convert all values to lowercase.
    2. Remove punctuation from each value.
    3. Clean up any numbers in each value.
    4. Split each value by semicolon (;).
    5. Remove duplicate words and leading/trailing whitespaces from each value.
    6. Join the cleaned words back into a single string.
    
    Parameters:
    - column (pandas.Series): The column to be cleaned.
    
    Returns:
    - pandas.Series: The cleaned column.
    """
    
    cleaned = column.fillna('').apply(lambda x: x.lower()).apply(remove_punc).apply(clean_nums).str.split(';')
    # Use every ';'-separated item (previously only x[0], i.e. the first keyword / first author)
    cleaned = cleaned.apply(lambda x: list(dict.fromkeys([word.strip() for item in x for word in item.split()])))
    return cleaned.apply(lambda x: ' '.join(x))


def preprocess_data(data):
    """
    Preprocesses the data by cleaning and transforming the abstracts.

    Parameters:
    - data (pandas.DataFrame): The input data containing the abstracts.

    Returns:
    - clean_docs (list): A list of preprocessed documents.
    """
    
    data['abstract'] = data['abstract'].fillna('')
    #data = data[data.abstract.apply(len) > 50]
    
    # Do NOT drop rows here: every later script assumes row i of the matrix is row i of the
    # data file. Duplicates are handled (with your review) in the search-processing phase.
    dup_titles = data['title'].str.lower().str.strip().duplicated(keep=False)
    if dup_titles.any():
        print(f"Note: {dup_titles.sum()} articles share a title with another article "
              "(kept; check them if they weren't intentional during duplicate review).")
    
    data = data.reset_index(drop=True)
    pd_idx = data.index.tolist()

    keywords = clean_column(data.keywords)
    authors = clean_column(data.authors.apply(clean_text))
    journals = clean_column(data.journal)

    docs = data.loc[pd_idx, 'abstract'] + ' ' + data.loc[pd_idx, 'title'] + ' ' + keywords + ' ' + authors + ' ' + journals
    clean_docs = [remove_punc(doc.lower()) for doc in docs]
    clean_docs = [clean_nums(doc) for doc in clean_docs]
    clean_docs = [word_tokenize(doc) for doc in clean_docs]
    return clean_docs


def text_preprocess(clean_docs, custom_stopwords, relevant_languages):
    """
    Preprocesses the given documents by performing lemmatization and generating stopwords.

    Parameters:
    clean_docs (list): A list of documents to be preprocessed.
    custom_stopwords (list): A list of custom stopwords to be added to the default set of stopwords.
    relevant_languages (list): A list of relevant languages to consider when lemmatizing the documents.

    Returns:
    tuple: A tuple containing the lemmatized vector and the set of stopwords.
    """
    # Create a lemmatizer object
    lemmatizer = WordNetLemmatizer()
    
    ##STOPWORDS
    # Define a set of stopwords to remove from the documents
    default_english_bool = False
    stop_words = set()
    for language in relevant_languages:
        try:
            stop_words.update(set(stopwords.words(language)))
        except:
            print(f"Warning: Could not find stopwords for language '{language}'")
            if not default_english_bool:
                stop_words.update(set(stopwords.words('english')))
                default_english_bool = True
                print(". Using English stopwords instead.")

    # Add custom stopwords
    stop_words.update([word.strip() for word in custom_stopwords.split(',')])

    ##LEMMATIZE
    # Lemmatize stopwords and add to stop_words
    lem_stop = list(map(lemmatizer.lemmatize, stop_words))
    stop_words.update(lem_stop)

    lemmatized_docs   = [list(map(lemmatizer.lemmatize, doc)) for doc in clean_docs]
    lemmatized_vector = ['' for n in range(len(lemmatized_docs))]

    # Apply lemmatization to each word in the document and join back into a string
    for idx, lem_dos in enumerate(lemmatized_docs):
        for lem_word in lem_dos:
            if len(lem_word) > 1:
                lemmatized_vector[idx] += ' ' + lem_word
            
    lemmatized_vector = [clean_nums(doc) for doc in lemmatized_vector]
    
    return lemmatized_vector, stop_words


def tfidf_vectorize(lemmatized_vector, max_doc_freq, stop_words, ngram_range):
    """
    Vectorize the lemmatized documents using TF-IDF (Term Frequency-Inverse Document Frequency).

    Parameters:
    lemmatized_vector : list
        A list of lemmatized documents.
    max_doc_freq : float
        The maximum document frequency. Terms with a document frequency higher than this value will be ignored.
    stop_words : set
        A set of stop words to be removed from the documents.
    ngram_range : tuple
        The range of n-grams to be considered. For example, (1, 2) means both unigrams and bigrams will be considered.

    Returns:
    vectorizer_tfidf : TfidfVectorizer
        The fitted TF-IDF vectorizer.
    doc_term_mat : scipy.sparse.csr_matrix
        The document-term matrix representing the TF-IDF values.
    terms : list
        The terms in the vocabulary.
    """
    # The optimal min_doc_freq value is typically around 1-2% of the total number of documents.
    min_doc_freq = int(np.mean([len(lemmatized_vector) * 0.01, len(lemmatized_vector) * 0.02]))
    
    vectorizer_tfidf = TfidfVectorizer(
        max_df=max_doc_freq,
        min_df=min_doc_freq,
        stop_words=list(stop_words),
        use_idf=True,
        ngram_range=ngram_range,
        token_pattern=r'(?u)\b\w*[a-zA-Z]+\w*\b'
    )
    
    # Fit the vectorizer to the lemmatized documents and transform the documents into a document-term matrix
    doc_term_mat = vectorizer_tfidf.fit_transform(lemmatized_vector)
    
    # Get the terms in the vocabulary
    terms = vectorizer_tfidf.get_feature_names_out()
    
    return vectorizer_tfidf, doc_term_mat, terms


def perform_svd(doc_term_mat, max_svd_components, plot_svd=True, min_variance=0.001, random_state=42):
    """
    LSA: truncated SVD of the document-term matrix, keeping the components that explain
    at least `min_variance` (0.1%) of the variance, up to `max_svd_components`.
    Rows of the result are scaled to unit length.
    
    One SVD fit. (This used to fit every possible component with ARPACK, pick the count,
    then fit a second SVD with that count. The first k components of an SVD don't depend
    on how many more are computed, so the second fit is unnecessary: we keep the first k.)
    
    Parameters:
        doc_term_mat (scipy.sparse matrix): The document-term matrix.
        max_svd_components (int): Upper limit on the number of components.
        plot_svd (bool, optional): Plot the explained variance ratio. Defaults to True.
        min_variance (float, optional): Smallest explained-variance ratio a component needs to be kept.
        random_state (int, optional): Seed for the randomized solver.
    
    Returns:
        tuple: (fitted TruncatedSVD with only the kept components, transformed document-term matrix)
    """
    n_fit = min(max_svd_components, min(doc_term_mat.shape) - 1)
    latent_sa = TruncatedSVD(n_fit, algorithm='randomized', n_iter=7, random_state=random_state)
    latent_sa.fit(doc_term_mat)
    
    if plot_svd:
        plt.plot(latent_sa.explained_variance_ratio_)
        plt.axhline(min_variance, color='r', linestyle='--')
        plt.xlabel('Component')
        plt.ylabel('Explained variance ratio')
        plt.show()
    
    # Keep components up to the last one explaining >= 0.1% of the variance
    above = np.where(latent_sa.explained_variance_ratio_ >= min_variance)[0]
    n_keep = above[-1] + 1 if above.size > 0 else n_fit
    if n_keep == n_fit and n_fit == max_svd_components:
        print(f"Note: all {n_fit} components explain >= {min_variance:.1%} of the variance, so the "
              "max_svd_components limit decided the count. Raise it in user_config.txt to keep more.")
    print(f"Number of LSA components kept: {n_keep}")
    
    # Drop the components beyond n_keep
    latent_sa.components_ = latent_sa.components_[:n_keep]
    latent_sa.explained_variance_ = latent_sa.explained_variance_[:n_keep]
    latent_sa.explained_variance_ratio_ = latent_sa.explained_variance_ratio_[:n_keep]
    latent_sa.singular_values_ = latent_sa.singular_values_[:n_keep]
    latent_sa.n_components = n_keep
    
    doc_term_mat_xfm = latent_sa.transform(doc_term_mat)
    doc_term_mat_xfm = Normalizer(copy=False).fit_transform(doc_term_mat_xfm)
    
    return latent_sa, doc_term_mat_xfm



####
##    START
####

# Load preprocessed data
config = load_user_config()
data = load_data(config)

# Get the configuration parameters
ngram_range = tuple(map(int, config.get('ngram_range', '1, 4').split(',')))
max_doc_freq = float(config.get('max_doc_freq', 0.5))
max_svd_components = int(config.get('max_svd_components', 500))
custom_stopwords = config.get('custom_stopwords', 'al, et, contents')
# config_list strips spaces: 'english, spanish' used to give ' spanish', so Spanish stopwords never loaded
relevant_languages = config_list(config, 'languages', 'english')
preprocess_pickle_filename = normalize_path(config.get('preprocess_pickle', './data/text_analysis/large_files/preprocessed_abstracts.pickle'))

# Preprocess the data by cleaning and transforming the abstracts
clean_docs = preprocess_data(data)

# Perform text preprocessing by lemmatizing the documents and generating stopwords
lemmatized_vector, stop_words = text_preprocess(clean_docs, custom_stopwords, relevant_languages)

# Vectorize the preprocessed data using TF-IDF
vectorizer_tfidf, doc_term_mat, terms = tfidf_vectorize(lemmatized_vector, max_doc_freq, stop_words, ngram_range)

# Perform Singular Value Decomposition (SVD) on the document-term matrix
latent_sa, doc_term_mat_xfm = perform_svd(doc_term_mat, max_svd_components)

# Serialize the preprocessed data
save_to_pickle([latent_sa, doc_term_mat_xfm, terms], preprocess_pickle_filename)