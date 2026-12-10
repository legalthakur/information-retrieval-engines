"""
Semantic (dense) search over CASTLE 2024 video transcripts using Sentence-BERT.

Each transcript segment is embedded with `all-MiniLM-L6-v2`. Natural-language
queries are embedded the same way, and segments are ranked by cosine similarity.

Usage:
  python semantic_search.py --transcripts-dir path/to/transcripts --top-k 10
  python semantic_search.py --transcripts-dir path/to/transcripts --query "somebody making coffee"

The transcripts folder should contain one .tar.gz archive per participant
(e.g. allie.tar.gz, bjorn.tar.gz) as distributed with the CASTLE 2024 dataset.
"""
import argparse
import glob
import os
import tarfile

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

DEFAULT_QUERIES = [
    "somebody using a portable electric kitchen gadget",
    "somebody operating the coffee machine",
    "somebody unwrapping a sweet snack and eating it",
    "somebody complimenting the food delicious tasty",
    "people singing song music",
    "small yellow octopus toy",
    "squirrel christmas tree ornament",
    "bird-shaped cookie cutter",
    "ace of spades cards",
    "partially eaten apple",
]


def load_segments(transcripts_dir):
    """Reads every text segment from every .tar.gz archive in the folder (in memory, no extraction to disk)."""
    segments = []
    tar_files = sorted(glob.glob(os.path.join(transcripts_dir, "*.tar.gz")))
    if not tar_files:
        raise SystemExit(f"No .tar.gz files found in {transcripts_dir}")

    for tar_path in tar_files:
        participant = os.path.basename(tar_path).replace(".tar.gz", "")
        print(f"Processing: {participant}")
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                name = os.path.basename(member.name)
                if not member.isfile() or name.startswith("._"):
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                text = handle.read().decode("utf-8", errors="ignore").strip()
                if not text:
                    continue

                # Timestamp heuristic: expects filenames ending in <...>_<MM>_<SS>.txt
                start_time = "00:00:00"
                parts = name.replace(".txt", "").replace(".json", "").split("_")
                if len(parts) >= 2:
                    start_time = f"00:{parts[-2][:2]}:{parts[-1][:2]}"

                segments.append({
                    "video_stream": f"{participant}/{os.path.dirname(member.name)}",
                    "file": member.name,
                    "start_time": start_time,
                    "text": text,
                })
    return segments


def search(model, corpus_embeddings, segments, query, top_k):
    query_embedding = model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    top = torch.topk(scores, k=min(top_k, len(segments)))
    rows = []
    for rank, (score, idx) in enumerate(zip(top.values, top.indices), start=1):
        seg = segments[idx.item()]
        rows.append({
            "rank": rank,
            "video_stream": seg["video_stream"],
            "file": seg["file"],
            "start_time": seg["start_time"],
            "similarity_score": round(score.item(), 4),
            "text": seg["text"][:120],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Sentence-BERT semantic search over CASTLE 2024 transcripts")
    parser.add_argument("--transcripts-dir", required=True)
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--query", help="Run a single query instead of the 10 evaluation queries")
    args = parser.parse_args()

    model = SentenceTransformer(args.model)
    segments = load_segments(args.transcripts_dir)
    print(f"Loaded {len(segments)} segments. Generating embeddings...")
    corpus_embeddings = model.encode([s["text"] for s in segments], convert_to_tensor=True, show_progress_bar=True)

    if args.query:
        print(search(model, corpus_embeddings, segments, args.query, args.top_k).to_string(index=False))
        return

    os.makedirs(args.outputs_dir, exist_ok=True)
    for i, query in enumerate(DEFAULT_QUERIES, start=1):
        df = search(model, corpus_embeddings, segments, query, args.top_k)
        out = os.path.join(args.outputs_dir, f"{i}_Transcript-Search.tsv")
        df.to_csv(out, sep="\t", index=False)
        print(f"Exported: {out}")


if __name__ == "__main__":
    main()
