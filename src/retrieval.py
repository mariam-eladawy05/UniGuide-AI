"""Retrieval algorithms extracted from notebook 02."""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import torch
from sentence_transformers import SentenceTransformer
import faiss
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
with CHUNKS_PATH.open(encoding="utf-8") as file:
    chunks = json.load(file)
corpus = [chunk["text"] for chunk in chunks]
tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=1,
    smooth_idf=True,
    sublinear_tf=False,
    norm="l2"
)

tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)
def retrieve_tfidf(question: str, k: int = 5) -> list[dict]:
    """
    Retrieve relevant university regulation chunks
    using TF-IDF and cosine similarity.

    Parameters
    ----------
    question : str
        User's natural language question.

    k : int
        Maximum number of chunks to retrieve.

    Returns
    -------
    list[dict]
        Ranked chunks with source metadata and scores.
    """

    # Validate input type
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    # Validate k
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    # Handle empty questions
    question = question.strip()

    if not question:
        return []

    # Prevent requesting more chunks than available
    k = min(k, len(chunks))

    # Transform question into TF-IDF vector
    query_vector = tfidf_vectorizer.transform([question])

    # Handle questions with no recognized vocabulary
    if query_vector.nnz == 0:
        return []

    # Calculate cosine similarity
    scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    # Rank documents in descending order
    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    retrieved_chunks = []

    for index in ranked_indices:

        score = float(scores[index])

        # Ignore zero-similarity documents
        if score <= 0:
            continue

        chunk = chunks[index]

        retrieved_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": chunk["text"],
            "score": score
        })

        if len(retrieved_chunks) == k:
            break

    return retrieved_chunks
def tokenize_bm25(text: str) -> list[str]:
    """
    Normalize and tokenize text for BM25 retrieval.
    """

    text = text.lower()

    tokens = re.findall(
        r"\b\w+(?:\.\d+)?\b",
        text
    )

    return tokens

bm25_corpus = [
    tokenize_bm25(text)
    for text in corpus
]
bm25_model = BM25Okapi(
    bm25_corpus,
    k1=1.5,
    b=0.75
)
def retrieve_bm25(question: str, k: int = 5) -> list[dict]:
    """
    Retrieve university regulation chunks using BM25.

    Parameters
    ----------
    question : str
        User's natural language question.

    k : int
        Maximum number of chunks to retrieve.

    Returns
    -------
    list[dict]
        Ranked chunks with source metadata and BM25 scores.
    """

    # Validate question type
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    # Validate k
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    # Handle empty questions
    question = question.strip()

    if not question:
        return []

    # Limit maximum results
    k = min(k, len(chunks))

    # Tokenize question
    query_tokens = tokenize_bm25(question)

    # Handle empty token lists
    if not query_tokens:
        return []

    # Remove out-of-vocabulary tokens
    query_tokens = [
        token for token in query_tokens
        if token in bm25_model.idf
    ]

    if not query_tokens:
        return []

    # Calculate BM25 relevance scores
    scores = bm25_model.get_scores(query_tokens)

    # Rank documents
    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    retrieved_chunks = []

    for index in ranked_indices:

        score = float(scores[index])

        # Ignore non-positive scores
        if score <= 0:
            continue

        chunk = chunks[index]

        retrieved_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": chunk["text"],
            "score": score
        })

        if len(retrieved_chunks) == k:
            break

    return retrieved_chunks
device = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=device
)
tokenizer = embedding_model.tokenizer

max_sequence_length = embedding_model.max_seq_length
# Semantic passage configuration
PASSAGE_MAX_TOKENS = 240
PASSAGE_OVERLAP = 40
PASSAGE_STRIDE = PASSAGE_MAX_TOKENS - PASSAGE_OVERLAP

assert tokenizer.is_fast, "A fast tokenizer is required."

assert (
    PASSAGE_MAX_TOKENS
    + tokenizer.num_special_tokens_to_add(pair=False)
    <= embedding_model.max_seq_length
)

semantic_passages = []

for chunk in chunks:

    original_text = chunk["text"]

    # Tokenize without truncating the original text
    encoded = tokenizer(
        original_text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    total_tokens = len(token_ids)

    start = 0
    passage_number = 1

    while start < total_tokens:

        end = min(
            start + PASSAGE_MAX_TOKENS,
            total_tokens
        )

        # Extract the corresponding original text
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        passage_text = original_text[
            char_start:char_end
        ]

        semantic_passages.append({
            "passage_id": (
                f"{chunk['chunk_id']}_P{passage_number:02d}"
            ),
            "parent_chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "academic_year": chunk["academic_year"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": passage_text,
            "token_start": start,
            "token_end": end,
            "token_count": end - start
        })

        if end == total_tokens:
            break

        start += PASSAGE_STRIDE
        passage_number += 1



semantic_corpus = [
    passage["text"]
    for passage in semantic_passages
]

document_embeddings = embedding_model.encode(
    semantic_corpus,
    batch_size=32,
    show_progress_bar=False,
    convert_to_numpy=True,
    normalize_embeddings=True
)

document_embeddings = np.ascontiguousarray(
    document_embeddings,
    dtype=np.float32
)
embedding_dimension = document_embeddings.shape[1]

faiss_index = faiss.IndexFlatIP(
    embedding_dimension
)

faiss_index.add(document_embeddings)
chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}
def retrieve_dense(question: str, k: int = 5) -> list[dict]:
    """
    Retrieve original knowledge base chunks using
    Sentence Transformer embeddings and FAISS.

    Passage-level scores are aggregated using
    maximum similarity per parent chunk.
    """

    # Validate question type
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    # Validate k
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    # Normalize question
    question = question.strip()

    # Handle empty and punctuation-only questions
    if not question or not any(
        char.isalnum() for char in question
    ):
        return []

    # Prevent silent query truncation
    query_token_count = len(
        tokenizer(
            question,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )["input_ids"]
    )

    if query_token_count > embedding_model.max_seq_length:
        raise ValueError(
            "Question exceeds the embedding model token limit."
        )

    # Limit result count
    k = min(k, len(chunks))

    # Generate normalized question embedding
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    # Search all semantic passages
    scores, indices = faiss_index.search(
        query_embedding,
        faiss_index.ntotal
    )

    # Aggregate scores by original chunk
    parent_scores = {}

    for score, index in zip(
        scores[0],
        indices[0]
    ):

        if index < 0:
            continue

        parent_id = semantic_passages[index][
            "parent_chunk_id"
        ]

        score = float(score)

        if parent_id not in parent_scores:

            parent_scores[parent_id] = score

        else:

            parent_scores[parent_id] = max(
                parent_scores[parent_id],
                score
            )

    # Deterministic parent-level ranking
    ranked_parents = sorted(
        parent_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    # Prepare standardized retrieval results
    retrieved_chunks = []

    for chunk_id, score in ranked_parents[:k]:

        chunk = chunk_lookup[chunk_id]

        retrieved_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": chunk["text"],
            "score": score
        })

    return retrieved_chunks
RRF_CONSTANT = 60

HYBRID_CANDIDATE_K = 30

RETRIEVAL_WEIGHTS = {
    "tfidf": 1.0,
    "bm25": 1.0,
    "dense": 1.0
}
def reciprocal_rank_fusion(
    ranked_results: dict,
    rrf_constant: int = 60,
    weights: dict | None = None
) -> list[tuple]:
    """
    Combine multiple ranked retrieval lists using
    Reciprocal Rank Fusion.

    Returns:
        Ranked tuples containing chunk IDs and
        combined RRF scores.
    """

    if rrf_constant <= 0:
        raise ValueError(
            "RRF constant must be positive."
        )

    if weights is None:
        weights = {
            method: 1.0
            for method in ranked_results
        }

    fused_scores = {}

    for method, results in ranked_results.items():

        weight = weights.get(method, 1.0)

        seen_ids = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            # Prevent duplicate contributions
            # from the same retrieval method
            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            contribution = (
                weight / (rrf_constant + rank)
            )

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + contribution
            )

    # Sort by score with deterministic tie-breaking
    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked_chunks
def retrieve_hybrid(
    question: str,
    k: int = 5
) -> list[dict]:
    """
    Retrieve university regulations using TF-IDF,
    BM25 and dense retrieval with RRF fusion.
    """

    # Validate question
    if not isinstance(question, str):
        raise TypeError(
            "Question must be a string."
        )

    # Validate k
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(
            "k must be an integer."
        )

    if k <= 0:
        raise ValueError(
            "k must be greater than zero."
        )

    question = question.strip()

    if not question or not any(
        char.isalnum() for char in question
    ):
        return []

    k = min(k, len(chunks))

    candidate_k = min(
        max(HYBRID_CANDIDATE_K, k),
        len(chunks)
    )

    # Retrieve candidates using all three methods
    ranked_results = {
        "tfidf": retrieve_tfidf(
            question,
            k=candidate_k
        ),

        "bm25": retrieve_bm25(
            question,
            k=candidate_k
        ),

        "dense": retrieve_dense(
            question,
            k=candidate_k
        )
    }

    # Fuse the ranked candidate lists
    fused_results = reciprocal_rank_fusion(
        ranked_results,
        rrf_constant=RRF_CONSTANT,
        weights=RETRIEVAL_WEIGHTS
    )

    # Return original chunks and metadata
    retrieved_chunks = []

    for chunk_id, score in fused_results[:k]:

        chunk = chunk_lookup[chunk_id]

        retrieved_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": chunk["text"],
            "score": float(score)
        })

    return retrieved_chunks
def retrieve(
    question: str,
    method: str = "hybrid",
    k: int = 5
) -> list[dict]:
    """
    Unified information retrieval interface.

    Parameters
    ----------
    question : str
        User's natural language question.

    method : str
        Retrieval algorithm:
        tfidf, bm25, dense or hybrid.

    k : int
        Maximum number of retrieved chunks.

    Returns
    -------
    list[dict]
        Ranked original chunks with source metadata.
    """

    if not isinstance(method, str):
        raise TypeError("Method must be a string.")

    method = method.strip().lower()

    retrieval_methods = {
        "tfidf": retrieve_tfidf,
        "bm25": retrieve_bm25,
        "dense": retrieve_dense,
        "hybrid": retrieve_hybrid
    }

    if method not in retrieval_methods:
        raise ValueError(
            f"Unsupported retrieval method: {method}. "
            f"Available methods: "
            f"{', '.join(retrieval_methods)}"
        )

    return retrieval_methods[method](
        question,
        k=k
    )
chunk_positions = {
    chunk["chunk_id"]: index
    for index, chunk in enumerate(chunks)
}
def retrieve_neighbor_chunks(
    chunk_id: str,
    radius: int = 1
) -> list[dict]:
    """
    Retrieve neighboring chunks from the same document
    and academic section.

    Prevent expansion across unrelated or
    non-consecutive document pages.
    """

    if not isinstance(chunk_id, str):

        raise TypeError(
            "Chunk ID must be a string."
        )

    if chunk_id not in chunk_positions:

        raise ValueError(
            f"Unknown chunk ID: {chunk_id}"
        )

    if (
        not isinstance(radius, int)
        or isinstance(radius, bool)
    ):

        raise TypeError(
            "Radius must be an integer."
        )

    if not 1 <= radius <= 3:

        raise ValueError(
            "Radius must be between 1 and 3."
        )

    position = chunk_positions[chunk_id]

    original_chunk = chunks[position]

    neighbors = []

    for direction in (-1, 1):

        previous_chunk = original_chunk

        for distance in range(1, radius + 1):

            neighbor_position = (
                position + direction * distance
            )

            if not 0 <= neighbor_position < len(chunks):

                break

            candidate = chunks[neighbor_position]

            if (
                candidate["document"]
                != original_chunk["document"]
            ):

                break

            if (
                candidate["section"]
                != original_chunk["section"]
            ):

                break

            if (
                abs(
                    candidate["page"]
                    - previous_chunk["page"]
                ) > 1
            ):

                break

            neighbors.append({
                "chunk_id": candidate["chunk_id"],
                "document": candidate["document"],
                "page": candidate["page"],
                "section": candidate["section"],
                "text": candidate["text"],
                "score": 0.0
            })

            previous_chunk = candidate

    neighbors.sort(
        key=lambda item: chunk_positions[
            item["chunk_id"]
        ]
    )

    return neighbors
