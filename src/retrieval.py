"""Knowledge Graph Entity Normalization and Multi-Strategy Subgraph Retrieval.

Changes vs. v1
--------------
* G_path / G_neigh are now SEMANTICALLY RANKED (v1 used alphabetical `sorted()`,
  which made the downstream `[:3]` fallback pick arbitrary paths).
* Batched + cached embeddings (v1 called encode() once per neighbour).
* Node text is name-only; entity_type is metadata, not embedding noise.
* Bounded path enumeration via one BFS per source (v1 did has_path + all_simple_paths
  for every (src, tgt) pair -> combinatorial blow-up on larger graphs).
* Optional FAISS index for node lookup.
* Emits `retrieval_report` + `path_scores` for observability.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

try:
    import faiss  # faiss-cpu

    _HAS_FAISS = True
except ImportError:  # graceful fallback, no hard dependency
    faiss = None
    _HAS_FAISS = False


class SubgraphRetriever:
    """Path-based, Neighbor-based and Fuzzy schema-based KG retrieval (FDRKG-LLM §4.2)."""

    def __init__(
        self,
        graph: nx.DiGraph,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.45,
        max_hops: int = 4,
        top_k_fuzzy: int = 3,
        top_k_path: int = 12,
        top_k_neighbor: int = 12,
        max_paths_enumerated: int = 2000,
        encode_batch_size: int = 64,
        use_faiss: bool = False,
        embedding_cache_limit: int = 20000,
    ) -> None:
        self.graph = graph
        self.similarity_threshold = similarity_threshold
        self.max_hops = max_hops
        self.top_k_fuzzy = top_k_fuzzy
        self.top_k_path = top_k_path
        self.top_k_neighbor = top_k_neighbor
        self.max_paths_enumerated = max_paths_enumerated
        self.encode_batch_size = encode_batch_size
        self.embedding_cache_limit = embedding_cache_limit

        self.embedder = SentenceTransformer(embedding_model_name)
        self._emb_dim = int(self.embedder.get_sentence_embedding_dimension())
        self._emb_cache: Dict[str, np.ndarray] = {}

        self.node_ids: List[str] = list(self.graph.nodes())
        self.node_texts: List[str] = [self._normalize_text(n) for n in self.node_ids]
        self.node_embeddings: np.ndarray = self._encode(self.node_texts)

        # exact-name lookup shortcut (guarantees score 1.0 for literal hits)
        self._name_to_node: Dict[str, str] = {}
        for node_id, text in zip(self.node_ids, self.node_texts):
            self._name_to_node.setdefault(text.lower(), node_id)

        self._faiss_index = None
        if use_faiss:
            if _HAS_FAISS:
                self._faiss_index = faiss.IndexFlatIP(self._emb_dim)
                self._faiss_index.add(np.ascontiguousarray(self.node_embeddings, dtype="float32"))
                logger.info("FAISS IndexFlatIP built over %d KG nodes.", len(self.node_ids))
            else:
                logger.warning("use_faiss=True but faiss is not installed; using dense matmul.")

        self.last_retrieval_report: Dict[str, Any] = {}

    # ------------------------------------------------------------------ utils

    @staticmethod
    def _normalize_text(raw: str) -> str:
        """`Outer_Race_Spalling` -> `Outer Race Spalling`."""
        return re.sub(r"\s+", " ", raw.replace("_", " ").replace("-", " ")).strip()

    @classmethod
    def _path_to_text(cls, path_str: str) -> str:
        return cls._normalize_text(path_str.replace("->", " "))

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        """Batched encode with a bounded cache."""
        if len(texts) == 0:
            return np.zeros((0, self._emb_dim), dtype="float32")

        missing = [t for t in dict.fromkeys(texts) if t not in self._emb_cache]
        if missing:
            vecs = self.embedder.encode(
                missing,
                normalize_embeddings=True,
                batch_size=self.encode_batch_size,
                show_progress_bar=False,
            )
            vecs = np.asarray(vecs, dtype="float32")
            if len(self._emb_cache) < self.embedding_cache_limit:
                for text, vec in zip(missing, vecs):
                    self._emb_cache[text] = vec
            else:  # cache full: still need vectors for this call
                transient = dict(zip(missing, vecs))
                return np.stack([self._emb_cache.get(t, transient[t]) for t in texts])

        return np.stack([self._emb_cache[t] for t in texts])

    def format_path_string(self, path_nodes: List[str]) -> str:
        """['A', 'B'] -> 'A->relation->B'."""
        if len(path_nodes) < 2:
            return path_nodes[0] if path_nodes else ""
        segments: List[str] = [path_nodes[0]]
        for u, v in zip(path_nodes[:-1], path_nodes[1:]):
            rel = self.graph.edges[u, v].get("relation", "related_to")
            segments.append(f"{rel}->{v}")
        return "->".join(segments)

    # ------------------------------------------------------- semantic ranking

    def rank_paths(
        self, query_text: str, paths: Sequence[str], top_k: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """Rank reasoning paths by cosine similarity to the query (batched)."""
        if not paths:
            return []
        unique_paths = list(dict.fromkeys(paths))
        path_embs = self._encode([self._path_to_text(p) for p in unique_paths])
        query_emb = self._encode([self._normalize_text(query_text)])[0]
        sims = path_embs @ query_emb  # normalized -> dot == cosine
        order = np.argsort(-sims)
        if top_k is not None:
            order = order[:top_k]
        return [(unique_paths[i], round(float(sims[i]), 4)) for i in order]

    # ------------------------------------------------------ entity linking

    def normalize_entities(
        self, candidate_phrases: List[str], top_k: int = 2
    ) -> List[Tuple[str, str, float]]:
        """Align extracted phrases to canonical KG nodes."""
        if not candidate_phrases:
            return []

        matched: Dict[str, Tuple[str, str, float]] = {}
        pending: List[str] = []

        # 1) literal hits first
        for phrase in candidate_phrases:
            key = self._normalize_text(phrase).lower()
            node_id = self._name_to_node.get(key)
            if node_id is not None:
                matched[node_id] = (
                    node_id,
                    self.graph.nodes[node_id].get("entity_type", "unknown"),
                    1.0,
                )
            else:
                pending.append(phrase)

        # 2) semantic linking for the rest
        if pending:
            texts = [self._normalize_text(p) for p in pending]
            query_embs = self._encode(texts)
            k = min(top_k, len(self.node_ids))
            if self._faiss_index is not None:
                sims, idxs = self._faiss_index.search(
                    np.ascontiguousarray(query_embs, dtype="float32"), k
                )
            else:
                sim_matrix = query_embs @ self.node_embeddings.T
                idxs = np.argsort(-sim_matrix, axis=1)[:, :k]
                sims = np.take_along_axis(sim_matrix, idxs, axis=1)

            for row in range(len(pending)):
                for col in range(k):
                    score = float(sims[row, col])
                    if score < self.similarity_threshold:
                        continue
                    node_id = self.node_ids[int(idxs[row, col])]
                    prev = matched.get(node_id)
                    if prev is None or score > prev[2]:
                        matched[node_id] = (
                            node_id,
                            self.graph.nodes[node_id].get("entity_type", "unknown"),
                            round(score, 4),
                        )

        return sorted(matched.values(), key=lambda item: item[2], reverse=True)

    # -------------------------------------------------- bounded enumeration

    def _enumerate_paths(
        self, sources: Sequence[str], targets: Sequence[str], cutoff: int
    ) -> Tuple[Dict[str, List[str]], bool]:
        """One bounded BFS per source, then enumerate only reachable targets."""
        target_set = set(targets)
        found: Dict[str, List[str]] = {}
        for src in dict.fromkeys(sources):
            if src not in self.graph:
                continue
            reach = nx.single_source_shortest_path_length(self.graph, src, cutoff=cutoff)
            local_targets = [t for t in target_set if t in reach and t != src]
            for tgt in local_targets:
                for path in nx.all_simple_paths(self.graph, src, tgt, cutoff=cutoff):
                    key = self.format_path_string(path)
                    if key not in found:
                        found[key] = path
                        if len(found) >= self.max_paths_enumerated:
                            return found, True
        return found, False

    # --------------------------------------------------------- three modes

    def retrieve_path_subgraph(
        self, seed_nodes: List[str], target_types: List[str]
    ) -> List[str]:
        """Algorithm 1: multi-hop paths between seeds and toward intent types."""
        target_nodes = [
            n
            for n, attrs in self.graph.nodes(data=True)
            if attrs.get("entity_type") in target_types
        ]
        paths, truncated = self._enumerate_paths(
            sources=seed_nodes,
            targets=list(seed_nodes) + target_nodes,
            cutoff=self.max_hops,
        )
        if truncated:
            logger.warning("Path enumeration hit cap=%d; results truncated.", self.max_paths_enumerated)
        return list(paths.keys())

    def retrieve_neighbor_subgraph(
        self, seed_nodes: List[str], query_text: str
    ) -> List[str]:
        """1-hop triples + semantically relevant 2-hop expansion (single batch encode)."""
        one_hop: List[str] = []
        expansion: List[Tuple[str, str]] = []  # (one_hop_prefix, second_node)
        neighbor_names: List[str] = []

        for seed in dict.fromkeys(seed_nodes):
            if seed not in self.graph:
                continue
            for nbr in self.graph.successors(seed):
                rel = self.graph.edges[seed, nbr].get("relation", "related_to")
                prefix = f"{seed}->{rel}->{nbr}"
                one_hop.append(prefix)
                neighbor_names.append(self._normalize_text(nbr))
                for second in self.graph.successors(nbr):
                    rel2 = self.graph.edges[nbr, second].get("relation", "related_to")
                    expansion.append((prefix, f"{rel2}->{second}"))

        if not one_hop:
            return []

        unique_names = list(dict.fromkeys(neighbor_names))
        name_embs = self._encode(unique_names)
        query_emb = self._encode([self._normalize_text(query_text)])[0]
        name_sims = dict(zip(unique_names, (name_embs @ query_emb).tolist()))

        triples = list(dict.fromkeys(one_hop))
        name_by_prefix = dict(zip(one_hop, neighbor_names))
        for prefix, suffix in expansion:
            if name_sims.get(name_by_prefix[prefix], 0.0) >= self.similarity_threshold:
                triples.append(f"{prefix}->{suffix}")

        return list(dict.fromkeys(triples))

    def retrieve_fuzzy_subgraph(self, query_text: str) -> List[str]:
        """Schema-level fallback when explicit entities are sparse/ambiguous."""
        roots = [
            n
            for n, attrs in self.graph.nodes(data=True)
            if attrs.get("entity_type") in ("equipment", "component", "fault_mode")
        ]
        leaves = [
            n
            for n, attrs in self.graph.nodes(data=True)
            if attrs.get("entity_type") in ("root_cause", "remediation_action")
        ]
        paths, _ = self._enumerate_paths(roots, leaves, cutoff=self.max_hops)
        ranked = self.rank_paths(query_text, list(paths.keys()), top_k=self.top_k_fuzzy)
        return [p for p, _ in ranked]

    # ------------------------------------------------------------- pipeline

    def retrieve_combined_subgraph(
        self,
        query_text: str,
        extracted_entities: List[str],
        target_intent_types: List[str],
    ) -> Dict[str, Any]:
        """Full retrieval pipeline. Every bucket is ranked by query relevance."""
        normalized = self.normalize_entities(extracted_entities)
        seed_nodes = [item[0] for item in normalized]

        raw_path = self.retrieve_path_subgraph(seed_nodes, target_intent_types)
        raw_neigh = self.retrieve_neighbor_subgraph(seed_nodes, query_text)

        ranked_path = self.rank_paths(query_text, raw_path, top_k=self.top_k_path)
        ranked_neigh = self.rank_paths(query_text, raw_neigh, top_k=self.top_k_neighbor)

        g_path = [p for p, _ in ranked_path]
        g_neigh = [p for p, _ in ranked_neigh]
        g_fuzzy = self.retrieve_fuzzy_subgraph(query_text) if not g_path else []

        path_scores: Dict[str, float] = {}
        for p, s in ranked_path + ranked_neigh:
            path_scores[p] = max(path_scores.get(p, 0.0), s)

        # globally ranked pool: prefer this downstream instead of bucket concat
        pool = list(dict.fromkeys(g_path + g_neigh + g_fuzzy))
        g_ranked = [p for p, _ in self.rank_paths(query_text, pool)]

        self.last_retrieval_report = {
            "n_extracted_phrases": len(extracted_entities),
            "n_seed_nodes": len(seed_nodes),
            "n_raw_path": len(raw_path),
            "n_raw_neighbor": len(raw_neigh),
            "n_kept_path": len(g_path),
            "n_kept_neighbor": len(g_neigh),
            "n_fuzzy": len(g_fuzzy),
            "fuzzy_triggered": bool(g_fuzzy),
            "ranking": "semantic_cosine",
            "faiss_enabled": self._faiss_index is not None,
        }

        return {
            "normalized_entities": normalized,
            "seed_nodes": seed_nodes,
            "G_path": g_path,
            "G_neigh": g_neigh,
            "G_fuzzy": g_fuzzy,
            "G_ranked": g_ranked,
            "path_scores": path_scores,
            "retrieval_report": self.last_retrieval_report,
        }