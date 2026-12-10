"""
Full-text search engine over the Project Gutenberg corpus (~70k books, ~10 GB),
built from scratch in pure Python (no search libraries).

Retrieval models:
  * structured - exact token overlap against metadata (title, author, bookshelf)
  * vsm        - Vector Space Model with log-scaled TF-IDF weighting
  * bm25       - Okapi BM25 (k1=1.5, b=0.75)

Usage:
  python search_engine.py --books-dir books --metadata metadata.csv
  python search_engine.py --max-books 5000          # quick run on a subset
  python search_engine.py --no-interactive          # only write evaluation TSVs
"""
import argparse
import os
import re
import csv
import math
import time
from collections import defaultdict, Counter

# --- CONFIGURATION (overridable from the command line) ---
BOOKS_DIR = 'books'
OUTPUTS_DIR = 'outputs'
METADATA_FILE = 'metadata.csv'

# Set to a number (e.g. 10000) to index a subset if you run low on RAM.
# None = index the full corpus.
MAX_BOOKS_TO_INDEX = None

# --- GLOBAL DATA STRUCTURES ---
inverted_index = defaultdict(lambda: defaultdict(int)) 
doc_lengths = {} 
metadata = {}    
N = 0            
avgdl = 0        

# The 6 Required Evaluation Queries
evaluation_queries = {
    1: "to be, or not to be",
    2: "English Grammar",
    3: "Philip K Dick",
    4: "Jabberwocky",
    5: "Gutenberg",
    6: "Dornröschen"
}

def preprocess(text):
    """Extracts alphanumeric words and converts to lowercase."""
    return re.findall(r'\b\w+\b', str(text).lower())

def load_metadata():
    """Loads metadata.csv into memory."""
    print("Loading metadata...")
    try:
        with open(METADATA_FILE, 'r', encoding='utf-8', errors='ignore') as f:
            sample = f.read(1024)
            f.seek(0)
            delimiter = '\t' if '\t' in sample else ','
            reader = csv.DictReader(f, delimiter=delimiter) 
            for row in reader:
                if 'gutenberg_id' in row:
                    metadata[row['gutenberg_id']] = row
        print(f"Loaded {len(metadata)} metadata records.")
    except Exception as e:
        print(f"Metadata error: {e}")

def build_full_index():
    """Builds a full inverted index of ALL words in the corpus."""
    global N, avgdl
    print("Building FULL Inverted Index... (This will take time and RAM!)")
    
    total_words = 0
    files =[f for f in os.listdir(BOOKS_DIR) if f.endswith('.txt')]
    
    if MAX_BOOKS_TO_INDEX:
        files = files[:MAX_BOOKS_TO_INDEX]
        
    total_files = len(files)
    start_time = time.time()
    
    for count, filename in enumerate(files, 1):
        doc_id = filename.replace('.txt', '')
        filepath = os.path.join(BOOKS_DIR, filename)
        
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
                
            # Extract all words
            tokens = preprocess(text)
            length = len(tokens)
            
            if length == 0: continue
            
            doc_lengths[doc_id] = length
            total_words += length
            N += 1
            
            # Count word frequencies in this document rapidly
            term_counts = Counter(tokens)
            
            # Add to the global inverted index
            for term, freq in term_counts.items():
                inverted_index[term][doc_id] += freq
                
        except (OSError, UnicodeDecodeError):
            pass  # Skip unreadable / corrupted files
            
        # Print progress every 1000 books
        if count % 1000 == 0:
            elapsed = round(time.time() - start_time, 1)
            print(f"  -> Indexed {count}/{total_files} books... ({elapsed}s elapsed)")
            
    avgdl = total_words / N if N > 0 else 0
    print(f"\nFull Index built in {round(time.time() - start_time, 1)} seconds!")
    print(f"Total documents indexed: {N}. Average Doc Length: {round(avgdl, 2)}")
    print(f"Total unique words in vocabulary: {len(inverted_index)}")

# --- RETRIEVAL MODELS ---

def search_structured(query_tokens):
    scores = {}
    query_set = set(query_tokens)
    for doc_id, meta in metadata.items():
        meta_text = f"{meta.get('title', '')} {meta.get('author', '')} {meta.get('gutenberg_bookshelf', '')}"
        meta_tokens = set(preprocess(meta_text))
        
        overlap = len(query_set.intersection(meta_tokens))
        if overlap > 0:
            scores[doc_id] = overlap / len(query_set)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def search_vsm(query_tokens):
    scores = defaultdict(float)
    query_freq = Counter(query_tokens)
    
    for token, q_tf in query_freq.items():
        df = len(inverted_index.get(token, {}))
        if df == 0: continue
        idf = math.log(N / df)
        q_weight = (1 + math.log(q_tf)) * idf
        
        for doc_id, tf in inverted_index[token].items():
            d_weight = (1 + math.log(tf)) * idf
            scores[doc_id] += q_weight * d_weight
            
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def search_bm25(query_tokens):
    k1 = 1.5
    b = 0.75
    scores = defaultdict(float)
    
    for token in set(query_tokens):
        df = len(inverted_index.get(token, {}))
        if df == 0: continue
        idf = math.log(((N - df + 0.5) / (df + 0.5)) + 1)
        
        for doc_id, tf in inverted_index[token].items():
            dl = doc_lengths.get(doc_id, 0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (dl / avgdl)) if avgdl > 0 else tf + k1
            
            scores[doc_id] += idf * (numerator / denominator)
            
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# --- SNIPPET GENERATION ---
def get_snippet(doc_id, query_tokens):
    """Returns the first line of the book containing a query term, plus its line number."""
    filepath = os.path.join(BOOKS_DIR, f"{doc_id}.txt")
    target_words = set(query_tokens)
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line_lower = line.lower()
                if any(q in line_lower for q in target_words):
                    line_tokens = set(preprocess(line_lower))
                    if target_words.intersection(line_tokens):
                        return line.strip()[:100], line_num
    except OSError:
        pass
    return "No preview available", ""

# --- MAIN EXECUTION ---
def parse_args():
    parser = argparse.ArgumentParser(description="Project Gutenberg search engine (Structured / TF-IDF VSM / BM25)")
    parser.add_argument("--books-dir", default=BOOKS_DIR, help="Folder containing <gutenberg_id>.txt files")
    parser.add_argument("--metadata", default=METADATA_FILE, help="Path to metadata.csv")
    parser.add_argument("--outputs-dir", default=OUTPUTS_DIR, help="Where to write evaluation TSV files")
    parser.add_argument("--max-books", type=int, default=MAX_BOOKS_TO_INDEX, help="Index only the first N books")
    parser.add_argument("--no-interactive", action="store_true", help="Skip the interactive query prompt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    BOOKS_DIR, METADATA_FILE, OUTPUTS_DIR, MAX_BOOKS_TO_INDEX = (
        args.books_dir, args.metadata, args.outputs_dir, args.max_books)

    if not os.path.exists(OUTPUTS_DIR):
        os.makedirs(OUTPUTS_DIR)

    # 1. Initialization
    load_metadata()
    build_full_index()
    
    models = {"structured": search_structured, "vsm": search_vsm, "bm25": search_bm25}
    
    # 2. Generate TSV files for the assignment submission
    print("\n" + "="*50)
    print("PHASE 1: Generating TSV files for evaluation queries...")
    for q_nr, q_text in evaluation_queries.items():
        query_tokens = preprocess(q_text)
        print(f"-> Processing Query {q_nr}: '{q_text}'")
        
        for model_name, model_func in models.items():
            results = model_func(query_tokens)[:100]
            
            filename = os.path.join(OUTPUTS_DIR, f"{q_nr}_{model_name}.tsv")
            with open(filename, 'w', encoding='utf-8', newline='') as tsvfile:
                writer = csv.writer(tsvfile, delimiter='\t')
                writer.writerow(['rank', 'id', 'similarity_score', 'preview', 'start_line_number'])
                
                for rank, (doc_id, score) in enumerate(results, start=1):
                    preview, line_num = get_snippet(doc_id, query_tokens)
                    writer.writerow([rank, doc_id, round(score, 4), preview, line_num])
                    
    print(f"\nSUCCESS! All 18 TSV files have been created in '{OUTPUTS_DIR}'.")

    if args.no_interactive:
        raise SystemExit(0)

    # 3. Textual Query Interface (Interactive Mode)
    print("\n" + "="*50)
    print("PHASE 2: INTERACTIVE QUERY INTERFACE")
    print("Type any query to search the indexed books. Type 'exit' to quit.")
    print("="*50)
    
    while True:
        user_input = input("\nEnter your query: ")
        if user_input.lower() in ['exit', 'quit']:
            print("Exiting Search Engine. Goodbye!")
            break
            
        if not user_input.strip():
            continue
            
        user_tokens = preprocess(user_input)
        if not user_tokens:
            print("Query contains no valid words.")
            continue
            
        print("\nSearching with BM25...")
        start_q = time.time()
        results = search_bm25(user_tokens)[:5] # Get top 5
        
        if not results:
            print("No matching documents found.")
            continue
            
        print(f"Top 5 Results (Found in {round(time.time() - start_q, 4)} seconds):")
        for rank, (doc_id, score) in enumerate(results, 1):
            meta = metadata.get(doc_id, {})
            title = meta.get('title', 'Unknown Title')
            author = meta.get('author', 'Unknown Author')
            preview, _ = get_snippet(doc_id, user_tokens)
            
            print(f"{rank}. [Score: {round(score, 2)}] Doc ID: {doc_id}")
            print(f"   Title: {title}")
            print(f"   Author: {author}")
            print(f"   Snippet: \"{preview}...\"")