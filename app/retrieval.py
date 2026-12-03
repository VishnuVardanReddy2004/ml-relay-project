
from pathlib import Path
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "results" / "chunks.json"
INSPECTION_FILE = BASE_DIR / "results" / "q09_retrieval_inspection.json"

INSPECTION_QUERY = "What are the benefits of dynamic chunk sizes?"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TFIDF_WEIGHT = 0.5
SEMANTIC_WEIGHT = 0.5
DEFAULT_CANDIDATE_K = 20


CONFIGURATIONS = [
    {"name": "tfidf_top3", "method": "tfidf", "top_k": 3, "unique_pages": False},
    {"name": "tfidf_top5", "method": "tfidf", "top_k": 5, "unique_pages": False},
    {"name": "tfidf_top5_unique_pages", "method": "tfidf", "top_k": 5, "unique_pages": True},
    {"name": "tfidf_top8", "method": "tfidf", "top_k": 8, "unique_pages": False},

    {"name": "semantic_top3", "method": "semantic", "top_k": 3, "unique_pages": False},
    {"name": "semantic_top5", "method": "semantic", "top_k": 5, "unique_pages": False},
    {"name": "semantic_top5_unique_pages", "method": "semantic", "top_k": 5, "unique_pages": True},
    {"name": "semantic_top8", "method": "semantic", "top_k": 8, "unique_pages": False},

    {"name": "hybrid_top3", "method": "hybrid", "top_k": 3, "unique_pages": False},
    {"name": "hybrid_top5", "method": "hybrid", "top_k": 5, "unique_pages": False},
    {"name": "hybrid_top5_unique_pages", "method": "hybrid", "top_k": 5, "unique_pages": True},
    {"name": "hybrid_top8", "method": "hybrid", "top_k": 8, "unique_pages": False},

    {
        "name": "two_stage_top3",
        "method": "two_stage",
        "top_k": 3,
        "unique_pages": False,
        "candidate_k": 20
    },
    {
        "name": "two_stage_top5",
        "method": "two_stage",
        "top_k": 5,
        "unique_pages": False,
        "candidate_k": 20
    },
    {
        "name": "two_stage_top5_unique_pages",
        "method": "two_stage",
        "top_k": 5,
        "unique_pages": True,
        "candidate_k": 20
    },
    {
        "name": "two_stage_top8",
        "method": "two_stage",
        "top_k": 8,
        "unique_pages": False,
        "candidate_k": 20
    }
]


class RetrievalEngine:

    def __init__(
        self,
        chunks,
        ngram_range=(1, 2),
        min_score=0.0,
        embedding_model=EMBEDDING_MODEL
    ):

        if not chunks:
            raise ValueError("Chunks cannot be empty.")

        self.chunks = chunks
        self.min_score = min_score

        required_fields = ["chunk_id", "paper", "page", "text"]

        for index, chunk in enumerate(chunks):

            missing = [
                field for field in required_fields
                if field not in chunk
            ]

            if missing:
                raise ValueError(
                    f"Chunk {index} is missing fields: {missing}"
                )

            if not isinstance(chunk["text"], str) or not chunk["text"].strip():
                raise ValueError(
                    f"Chunk {index} contains empty text."
                )

        texts = [chunk["text"] for chunk in chunks]

        # Build TF-IDF index once.
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=ngram_range
        )

        self.chunk_vectors = self.vectorizer.fit_transform(texts)

        # Load semantic model once.
        print("\nLoading semantic embedding model...")

        self.embedding_model = SentenceTransformer(embedding_model)

        print("Generating document embeddings...")

        self.chunk_embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        print(
            f"\nRetrieval engine initialized with {len(chunks)} chunks."
        )

    def search(
        self,
        query,
        top_k=5,
        min_score=None,
        unique_pages=False,
        method="tfidf",
        candidate_k=None
    ):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        valid_methods = ("tfidf", "semantic", "hybrid", "two_stage")

        if method not in valid_methods:
            raise ValueError(
                "method must be 'tfidf', 'semantic', 'hybrid', or 'two_stage'."
            )

        threshold = self.min_score if min_score is None else min_score

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or threshold < 0
        ):
            raise ValueError("min_score must be a non-negative number.")

        tfidf_scores = None
        semantic_scores = None
        candidate_count = len(self.chunks)

        # Two-stage retrieval:
        # Stage 1: TF-IDF candidate selection.
        # Stage 2: Semantic reranking of selected candidates.
        if method == "two_stage":

            if candidate_k is None:
                candidate_k = max(top_k * 4, DEFAULT_CANDIDATE_K)

            if (
                isinstance(candidate_k, bool)
                or not isinstance(candidate_k, int)
                or candidate_k <= 0
            ):
                raise ValueError(
                    "candidate_k must be a positive integer."
                )

            query_vector = self.vectorizer.transform([query])

            tfidf_scores = cosine_similarity(
                query_vector,
                self.chunk_vectors
            ).flatten()

            candidate_indices = np.argsort(
                -tfidf_scores,
                kind="stable"
            )[:min(candidate_k, len(self.chunks))]

            candidate_count = len(candidate_indices)

            # Encode the query once.
            query_embedding = self.embedding_model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True
            )[0]

            # Rerank only the TF-IDF candidates.
            candidate_embeddings = self.chunk_embeddings[candidate_indices]

            candidate_semantic_scores = (
                candidate_embeddings @ query_embedding
            )

            semantic_scores = np.zeros(
                len(self.chunks),
                dtype=float
            )

            semantic_scores[candidate_indices] = candidate_semantic_scores

            final_scores = semantic_scores

            ranked_indices = candidate_indices[
                np.argsort(-candidate_semantic_scores, kind="stable")
            ]

        else:

            # TF-IDF scoring.
            if method in ("tfidf", "hybrid"):

                query_vector = self.vectorizer.transform([query])

                tfidf_scores = cosine_similarity(
                    query_vector,
                    self.chunk_vectors
                ).flatten()

            # Semantic scoring.
            if method in ("semantic", "hybrid"):

                query_embedding = self.embedding_model.encode(
                    [query],
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )[0]

                semantic_scores = self.chunk_embeddings @ query_embedding

            # Combine scores.
            if method == "tfidf":
                final_scores = tfidf_scores

            elif method == "semantic":
                final_scores = semantic_scores

            else:
                final_scores = (
                    TFIDF_WEIGHT * tfidf_scores
                    + SEMANTIC_WEIGHT * semantic_scores
                )

            ranked_indices = np.argsort(
                -final_scores,
                kind="stable"
            )

        results = []
        used_pages = set()

        for index in ranked_indices:

            score = float(final_scores[index])

            if score < threshold:
                continue

            chunk = self.chunks[index]

            page_key = (
                chunk["paper"],
                chunk["page"]
            )

            if unique_pages and page_key in used_pages:
                continue

            used_pages.add(page_key)

            results.append({
                "chunk_id": chunk["chunk_id"],
                "paper": chunk["paper"],
                "page": chunk["page"],
                "score": round(score, 4),

                "tfidf_score": (
                    round(float(tfidf_scores[index]), 4)
                    if tfidf_scores is not None
                    else None
                ),

                "semantic_score": (
                    round(float(semantic_scores[index]), 4)
                    if semantic_scores is not None
                    else None
                ),

                "method": method,
                "candidate_count": candidate_count,
                "text": chunk["text"]
            })

            if len(results) >= top_k:
                break

        return results

    def evaluate_evidence(self, results, min_score):
        """
        Optional evidence gate.

        This does not prove that an answer is correct.
        It only checks whether retrieved evidence passes
        a configured threshold.
        """

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or min_score < 0
        ):
            raise ValueError(
                "min_score must be a non-negative number."
            )

        if not results:
            return {
                "has_evidence": False,
                "reason": "No passages retrieved.",
                "highest_score": 0.0
            }

        highest_score = max(
            item["score"] for item in results
        )

        if highest_score < min_score:
            return {
                "has_evidence": False,
                "reason": "Retrieved evidence is below the configured threshold.",
                "highest_score": highest_score
            }

        return {
            "has_evidence": True,
            "reason": "Retrieved evidence passed the configured threshold.",
            "highest_score": highest_score
        }

    def get_diagnostics(self, results):

        if not results:
            return {
                "retrieved_count": 0,
                "average_score": 0.0,
                "highest_score": 0.0,
                "papers_found": [],
                "pages_found": []
            }

        scores = [
            item["score"] for item in results
        ]

        return {
            "retrieved_count": len(results),

            "average_score": round(
                sum(scores) / len(scores), 4
            ),

            "highest_score": max(scores),

            "papers_found": sorted({
                item["paper"] for item in results
            }),

            "pages_found": sorted({
                (item["paper"], item["page"])
                for item in results
            })
        }


def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def inspect_q09(engine):

    all_results = []

    print("\n" + "=" * 70)
    print("THE RELAY - Q09 RETRIEVAL INSPECTION")
    print("=" * 70)

    print("\nQuestion:", INSPECTION_QUERY)

    for config in CONFIGURATIONS:

        print("\n" + "=" * 70)
        print("Configuration:", config["name"])
        print("=" * 70)

        results = engine.search(
            INSPECTION_QUERY,
            top_k=config["top_k"],
            unique_pages=config["unique_pages"],
            method=config["method"],
            candidate_k=config.get("candidate_k")
        )

        diagnostics = engine.get_diagnostics(results)

        print("\nMethod:", config["method"])
        print("Retrieved passages:", len(results))
        print("Candidate count:", config.get("candidate_k", "Not applicable"))
        print("Average score:", diagnostics["average_score"])
        print("Pages found:", diagnostics["pages_found"])

        configuration_record = {
            "configuration": config["name"],
            "question": INSPECTION_QUERY,
            "method": config["method"],
            "top_k": config["top_k"],
            "unique_pages": config["unique_pages"],
            "candidate_k": config.get("candidate_k"),
            "diagnostics": diagnostics,
            "passages": []
        }

        for rank, result in enumerate(results, start=1):

            passage_record = {
                "rank": rank,
                "chunk_id": result["chunk_id"],
                "paper": result["paper"],
                "page": result["page"],
                "score": result["score"],
                "tfidf_score": result["tfidf_score"],
                "semantic_score": result["semantic_score"],
                "candidate_count": result["candidate_count"],
                "text": result["text"]
            }

            configuration_record["passages"].append(
                passage_record
            )

            print("\n----------------------------------------")
            print("Rank:", rank)
            print("Paper:", result["paper"])
            print("Page:", result["page"])
            print("Chunk:", result["chunk_id"])
            print("Score:", result["score"])
            print("TF-IDF:", result["tfidf_score"])
            print("Semantic:", result["semantic_score"])
            print("\nPassage:")
            print(result["text"])

        all_results.append(configuration_record)

    return all_results


def save_inspection(results):

    INSPECTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        INSPECTION_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nInspection results saved:")
    print(INSPECTION_FILE)


def main():

    print("=" * 70)
    print("THE RELAY - RETRIEVAL ENGINE")
    print("=" * 70)

    chunks = load_chunks()

    print("\nTotal chunks:", len(chunks))

    engine = RetrievalEngine(chunks)

    results = inspect_q09(engine)

    save_inspection(results)

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
