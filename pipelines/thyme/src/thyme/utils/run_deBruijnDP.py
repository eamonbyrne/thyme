import csv
import os
import pickle

import hnswlib
import numpy as np
from tqdm import tqdm

import logging
logger = logging.getLogger(__name__)

AA = "ACDEFGHIKLMNPQRSTVWYX"
aa2i = {a: i for i, a in enumerate(AA)}
AA_UNKNOWN_INDEX = aa2i["X"]
RESIDUE_FEATURES = {
    "A": [0.25, -0.35, 0.0, 0.0, 0.0],
    "C": [0.45, -0.10, 0.0, 0.0, 1.0],
    "D": [-0.85, -0.10, -1.0, 0.0, 0.0],
    "E": [-0.75, 0.10, -1.0, 0.0, 0.0],
    "F": [0.85, 0.55, 0.0, 1.0, 0.0],
    "G": [0.00, -1.00, 0.0, 0.0, 0.0],
    "H": [-0.10, 0.20, 0.25, 0.5, 0.0],
    "I": [1.00, 0.45, 0.0, 0.0, 0.0],
    "K": [-0.90, 0.40, 1.0, 0.0, 0.0],
    "L": [0.95, 0.40, 0.0, 0.0, 0.0],
    "M": [0.70, 0.30, 0.0, 0.0, 1.0],
    "N": [-0.60, 0.00, 0.0, 0.0, 0.0],
    "P": [0.10, 0.05, 0.0, 0.0, 0.5],
    "Q": [-0.45, 0.15, 0.0, 0.0, 0.0],
    "R": [-0.95, 0.55, 1.0, 0.0, 0.0],
    "S": [-0.20, -0.35, 0.0, 0.0, 0.0],
    "T": [0.05, -0.15, 0.0, 0.0, 0.0],
    "V": [0.85, 0.20, 0.0, 0.0, 0.0],
    "W": [0.75, 0.85, 0.0, 1.0, 0.0],
    "Y": [0.30, 0.60, 0.0, 1.0, 0.0],
    "X": [0.0, 0.0, 0.0, 0.0, 0.0],
}


def encode(seq: str) -> np.ndarray:
    """Encode a sequence into integer indices; unknown residues map to 'X'."""
    return np.array([aa2i.get(aa, AA_UNKNOWN_INDEX) for aa in seq], dtype=np.int8)


def decode(indices) -> str:
    """Decode integer indices back into an amino-acid sequence string."""
    return "".join(AA[int(idx)] for idx in indices)


def encode_residue(aa: str) -> int:
    """Fast scalar lookup for a single residue; unknown residues map to 'X'."""
    return aa2i.get(aa, AA_UNKNOWN_INDEX)


def _build_residue_feature_table() -> np.ndarray:
    """Align the compact residue features to the project's amino-acid alphabet."""
    return np.asarray([RESIDUE_FEATURES[aa] for aa in AA], dtype=np.float32)


RESIDUE_FEATURE_TABLE = _build_residue_feature_table()
RESIDUE_FEATURE_DIM = RESIDUE_FEATURE_TABLE.shape[1]


def encode_node_features(seq: str) -> np.ndarray:
    """Embed a node by concatenating compact biologically informed residue features."""
    residue_indices = encode(seq)
    return RESIDUE_FEATURE_TABLE[residue_indices].reshape(-1).astype(np.float32, copy=False)


def encode_window_probs_features(window_probs: np.ndarray) -> np.ndarray:
    """Project LigandMPNN probabilities into the same compact feature space as graph nodes."""
    expected_rows = window_probs.astype(np.float32, copy=False) @ RESIDUE_FEATURE_TABLE
    return expected_rows.reshape(-1)


def ann_feature_dim(seq_length: int, use_residue_features: bool) -> int:
    """Return the flattened ANN embedding width for a node/window of `seq_length` residues."""
    return seq_length * (RESIDUE_FEATURE_DIM if use_residue_features else len(AA))


def encode_node_ann_features(seq: str, use_residue_features: bool) -> np.ndarray:
    """Encode graph nodes for ANN indexing using either compact residue features or one-hot identity."""
    if use_residue_features:
        return encode_node_features(seq)
    residue_indices = encode(seq)
    return np.eye(len(AA), dtype=np.float32)[residue_indices].reshape(-1)


def encode_window_probs_ann_features(window_probs: np.ndarray, use_residue_features: bool) -> np.ndarray:
    """Encode LigandMPNN window probabilities in the same ANN space as graph nodes."""
    if use_residue_features:
        return encode_window_probs_features(window_probs)
    return window_probs.astype(np.float32, copy=False).reshape(-1)


def _aa_index(aa: str) -> int:
    """Map residues to the ProteinMPNN alphabet; unknowns fall back to 'X'."""
    return aa2i.get(aa, AA_UNKNOWN_INDEX)

STREAM_MAGIC = "#THYME_DEBRUIJN_V1"
STREAM_MAGIC_BYTES = (STREAM_MAGIC + "\n").encode("utf-8")


def _should_stream_graph(path: str) -> bool:
    lowered = path.lower()
    return lowered.endswith(".tsv") or lowered.endswith(".txt")


def _is_stream_graph_file(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            header = fh.readline()
        return header == STREAM_MAGIC_BYTES
    except OSError:
        return False


def _save_graph_stream(graph: dict, path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(STREAM_MAGIC + "\n")
        for node in graph.keys():
            fh.write(f"N\t{node}\n")
        for prefix, edges in graph.items():
            if not edges:
                continue
            for suffix, score in edges.items():
                fh.write(f"E\t{prefix}\t{suffix}\t{score}\n")


def _load_graph_stream(path: str) -> dict:
    graph = {}
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n")
        if header != STREAM_MAGIC:
            raise ValueError(
                f"Unexpected header in de Bruijn graph stream file {path}: {header}"
            )
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            tag = parts[0]
            if tag == "N" and len(parts) >= 2:
                node = parts[1]
                graph.setdefault(node, {})
            elif tag == "E" and len(parts) >= 4:
                prefix, suffix, score_str = parts[1], parts[2], parts[3]
                graph.setdefault(prefix, {})
                graph[prefix][suffix] = float(score_str)
                graph.setdefault(suffix, {})
    return graph

def _count_reward(count: int, scale: float = 1.0, count_clip: int | None = None) -> float:
    """Map an observed count to a clipped log reward."""
    if count <= 0:
        return 0.0
    effective_count = min(int(count), int(count_clip)) if count_clip is not None else int(count)
    return float(scale * np.log(effective_count + 1))


def build_debruijn_graph(
    primary_kmers,
    lambda_edge=0.1,
    external_pickle_path=None,
    count_clip: int | None = None,
) -> dict:
    """
    Build a de Bruijn graph from primary k-mer counts only.
    primary_kmers: dict of {kmer_string: count}
    primary_k: int, primary k-mer length (hard enforced)
    other_ks: list of int, other k lengths (ignored here)
    other_k_bonus: float, longer-k reward multiplier (ignored here)
    bonus: float, bonus multiplier (ignored here)
    lambda_edge: float, scaling factor for edge weights   *** Most (>90%) k-mers occur only once, so you will likely want the lambda_edge to be small (e.g. 0.1) to avoid overly large edge weights for the small number of very frequent k-mers. ***
    count_clip: optional upper bound on the effective k-mer count used for scoring.
    Returns graph: dict {node: {next_node: score}}
    """
    if external_pickle_path is not None:
        cache_path = os.fspath(external_pickle_path)
        if os.path.exists(cache_path):
            if _is_stream_graph_file(cache_path):
                logger.info(f"Loading de Bruijn graph from stream file: {cache_path}")
                return _load_graph_stream(cache_path)
            logger.info(f"Loading de Bruijn graph from pickle file: {cache_path}")
            with open(cache_path, "rb") as f:
                graph = pickle.load(f)
            logger.info("Graph loaded from pickle.")
            return graph

    logger.info("Building de Bruijn graph (primary k-mers only)...")
    graph = {}
    nodes = set()
    for kmer in tqdm(primary_kmers, desc="Creating graph nodes"):
        prefix = kmer[:-1]
        suffix = kmer[1:]
        nodes.add(prefix)
        nodes.add(suffix)
    for node in nodes:
        graph[node] = {}
    logger.info(f"Number of nodes created: {len(nodes)}")
    # Add edges from primary k-mers only
    primary_edge_count = 0
    for kmer, count in tqdm(primary_kmers.items(), desc="Adding edges from k-mers"):
        prefix = kmer[:-1]
        suffix = kmer[1:]
        score = _count_reward(count, scale=lambda_edge, count_clip=count_clip)
        graph[prefix][suffix] = score
        primary_edge_count += 1
    logger.info(f"Number of primary k-mer edges added: {primary_edge_count}")
    if external_pickle_path is not None:
        cache_path = os.fspath(external_pickle_path)
        if _should_stream_graph(cache_path):
            logger.info(f"Saving de Bruijn graph to stream file: {cache_path}")
            _save_graph_stream(graph, cache_path)
            logger.info("Graph saved to stream file.")
        else:
            logger.info(f"Saving de Bruijn graph to pickle file: {cache_path}")
            with open(cache_path, "wb") as f:
                pickle.dump(graph, f)
            logger.info("Graph saved to pickle.")
    return graph


def build_reverse_debruijn_graph(graph, external_pickle_path=None) -> dict:
    """Build or load the reverse adjacency map for a de Bruijn graph."""
    if external_pickle_path is not None:
        cache_path = os.fspath(external_pickle_path)
        if os.path.exists(cache_path):
            if _is_stream_graph_file(cache_path):
                logger.info(f"Loading reverse de Bruijn graph from stream file: {cache_path}")
                return _load_graph_stream(cache_path)
            logger.info(f"Loading reverse de Bruijn graph from pickle file: {cache_path}")
            with open(cache_path, "rb") as f:
                reverse_graph = pickle.load(f)
            logger.info("Reverse graph loaded from pickle.")
            return reverse_graph

    logger.info("Building reverse de Bruijn graph...")
    reverse_graph = {node: {} for node in graph}
    reverse_edge_count = 0
    for src_node, edges in tqdm(graph.items(), desc="Reversing graph edges"):
        reverse_graph.setdefault(src_node, {})
        for dst_node, score in edges.items():
            reverse_graph.setdefault(dst_node, {})
            reverse_graph[dst_node][src_node] = score
            reverse_edge_count += 1
    logger.info(f"Number of reversed edges added: {reverse_edge_count}")

    if external_pickle_path is not None:
        cache_path = os.fspath(external_pickle_path)
        if _should_stream_graph(cache_path):
            logger.info(f"Saving reverse de Bruijn graph to stream file: {cache_path}")
            _save_graph_stream(reverse_graph, cache_path)
            logger.info("Reverse graph saved to stream file.")
        else:
            logger.info(f"Saving reverse de Bruijn graph to pickle file: {cache_path}")
            with open(cache_path, "wb") as f:
                pickle.dump(reverse_graph, f)
            logger.info("Reverse graph saved to pickle.")
    return reverse_graph

def build_ann_index(
    graph,
    primary_k,
    external_index_path=None,
    external_node_list_path=None,
    rebuild=False,
    use_residue_features: bool = True,
):
    """
    Build an hnswlib ANN index for all nodes in the de Bruijn graph.
    Returns the index and a list of nodes (to map back from ANN IDs).
    This should allow for much faster nearest-neighbor search when mapping 
    candidate start nodes to graph nodes.
    
    Parameters
    ----------
    rebuild : bool, optional
        If True, skip loading existing ANN index files and rebuild the index from scratch.
    """
    import os
    import pickle
    dim = ann_feature_dim(primary_k - 1, use_residue_features)
    # If an external_index_path is provided, define both index and node list file paths
    if external_index_path is not None:
        # Accept both .npz and .bin extensions for ANN index files
        index_file_npz = str(external_index_path)
        if index_file_npz.endswith('.bin'):
            index_file_npz = index_file_npz[:-4] + '.npz'
        elif not index_file_npz.endswith('.npz'):
            index_file_npz = index_file_npz + '.npz'
        index_file_bin = str(external_index_path)
        if index_file_bin.endswith('.npz'):
            index_file_bin = index_file_bin[:-4] + '.bin'
        elif not index_file_bin.endswith('.bin'):
            index_file_bin = index_file_bin + '.bin'
        nodes_file = str(external_node_list_path) if external_node_list_path is not None else None
        npz_exists = os.path.exists(index_file_npz)
        bin_exists = os.path.exists(index_file_bin)
        nodes_exists = os.path.exists(nodes_file) if nodes_file is not None else False
        if not rebuild:
            if npz_exists and nodes_exists:
                logger.info(f"Loading ANN index from .npz file: {index_file_npz}")
                index = hnswlib.Index(space='l2', dim=dim)
                try:
                    index.load_index(str(index_file_npz))
                    logger.info(f"Loading ANN node list from file: {nodes_file}")
                    with open(nodes_file, "rb") as f:
                        nodes = pickle.load(f)
                    logger.info("ANN index and node list loaded from .npz and node list files.")
                    return index, nodes
                except RuntimeError as exc:
                    logger.warning(
                        "Existing ANN cache is incompatible with the current ANN encoding; rebuilding. "
                        "Index file: %s | error: %s",
                        index_file_npz,
                        exc,
                    )
                    rebuild = True
            elif bin_exists and nodes_exists:
                logger.info(f"Loading ANN index from .bin file: {index_file_bin}")
                index = hnswlib.Index(space='l2', dim=dim)
                try:
                    index.load_index(str(index_file_bin))
                    logger.info(f"Loading ANN node list from file: {nodes_file}")
                    with open(nodes_file, "rb") as f:
                        nodes = pickle.load(f)
                    logger.info("ANN index and node list loaded from .bin and node list files.")
                    return index, nodes
                except RuntimeError as exc:
                    logger.warning(
                        "Existing ANN cache is incompatible with the current ANN encoding; rebuilding. "
                        "Index file: %s | error: %s",
                        index_file_bin,
                        exc,
                    )
                    rebuild = True
            elif (npz_exists or bin_exists) or nodes_exists:
                logger.warning(f"Warning: Only one of index (.npz or .bin) or node list file exists. Rebuilding both files.")

    nodes = [node for node in graph.keys() if len(node) == primary_k - 1]
    num_elements = len(nodes)

    if use_residue_features:
        logger.info("Encoding graph nodes into compact biologically informed vectors...")
    else:
        logger.info("Encoding graph nodes into residue-identity one-hot vectors...")
    data = np.empty((num_elements, dim), dtype=np.float32)
    for i, node in enumerate(tqdm(nodes, desc="Encoding nodes", unit="node")):
        data[i, :] = encode_node_ann_features(node, use_residue_features)

    index = hnswlib.Index(space='l2', dim=dim)
    index.init_index(max_elements=num_elements, ef_construction=200, M=16)
    logger.info("Building ANN index in batches...")
    batch_size = 100000
    for i in tqdm(range(0, num_elements, batch_size), desc="Adding items to ANN index", unit="batch"):
        end = min(i + batch_size, num_elements)
        index.add_items(data[i:end])

    # Save index and nodes if path is given
    if external_index_path is not None:
        logger.info(f"Saving ANN index to .bin file: {index_file_bin}")
        index.save_index(str(index_file_bin))
        logger.info(f"Saving ANN node list to file: {nodes_file}")
        with open(nodes_file, "wb") as f:
            pickle.dump(nodes, f)
        logger.info("ANN index (.bin) and node list saved.")

    return index, nodes

def select_confident_start_nodes_simple(
    graph,
    log_probs,
    primary_k,
    num_start_nodes=3,
    ann_index=None,
    node_list=None,
    top_k_ann=100,
    export_base_path=None,
    use_residue_features: bool = True,
):
    """
    For each sequence window, project the LigandMPNN probabilities into the
    same compact biological feature space used by the ANN, retrieve the nearest
    graph nodes, and then rerank by window probability.
    """

    k_minus_1 = primary_k - 1
    if log_probs.ndim == 3 and log_probs.shape[0] == 1:
        log_probs = log_probs.squeeze(0)
    if log_probs.ndim != 2 or log_probs.shape[1] != 21:
        raise ValueError(f"Expected log_probs shape (seq_length, 21), got {log_probs.shape}")
    if ann_index is None or node_list is None:
        logger.error("ANN index and node list must be provided for select_confident_start_nodes_simple.")
        raise ValueError("ANN index and node list must be provided for select_confident_start_nodes_simple.")

    exp_probs = np.exp(log_probs)
    normalized_probs = exp_probs / exp_probs.sum(axis=1, keepdims=True)
    seq_len = normalized_probs.shape[0]

    candidate_windows = []
    export_rows = []
    for i in range(seq_len - k_minus_1 + 1):
        window_probs = normalized_probs[i:i + k_minus_1]
        aa_indices = np.argmax(window_probs, axis=1)
        window_argmax_prob_sum = window_probs[np.arange(k_minus_1), aa_indices].sum()

        candidate_node = decode(aa_indices)
        candidate_vec = encode_window_probs_ann_features(
            window_probs,
            use_residue_features,
        ).reshape(1, -1)
        labels, distances = ann_index.knn_query(candidate_vec, k=min(top_k_ann, len(node_list)))
        ann_candidates = [node_list[l] for l in labels[0]]

        best_node = None
        best_window_prob_sum = -np.inf
        best_ann_distance = np.nan
        top_ann_distance = float(distances[0][0]) if distances.size else np.nan
        for node, ann_distance in zip(ann_candidates, distances[0]):
            if len(node) != k_minus_1:
                continue
            node_window_prob_sum = 0.0
            for pos, aa in enumerate(node):
                aa_idx = encode_residue(aa)
                node_window_prob_sum += window_probs[pos, aa_idx]
            if node_window_prob_sum > best_window_prob_sum:
                best_window_prob_sum = node_window_prob_sum
                best_node = node
                best_ann_distance = float(ann_distance)

        mapped_node = best_node if best_node else candidate_node
        prob_sum_gap = (
            window_argmax_prob_sum - best_window_prob_sum if best_window_prob_sum != -np.inf else 0.0
        )
        logger.info(
            f"Window {i}: candidate_node='{candidate_node}' mapped_node='{mapped_node}' | "
            f"candidate_prob_sum={window_argmax_prob_sum:.3f} | mapped_prob_sum={best_window_prob_sum:.3f} | "
            f"prob_sum_gap={prob_sum_gap:.3f} | mapped_ann_distance={best_ann_distance:.3f}"
        )
        candidate_windows.append((best_window_prob_sum, mapped_node, i))
        export_rows.append(
            (
                i,
                candidate_node,
                mapped_node,
                window_argmax_prob_sum,
                best_window_prob_sum,
                prob_sum_gap,
                top_ann_distance,
                best_ann_distance,
            )
        )

    if export_base_path is not None:
        export_base_path = os.fspath(export_base_path)
        export_dir = os.path.dirname(export_base_path)
        if export_dir:
            os.makedirs(export_dir, exist_ok=True)
        np.savez_compressed(
            export_base_path + ".npz",
            window_index=np.array([row[0] for row in export_rows], dtype=np.int32),
            candidate_node=np.array([row[1] for row in export_rows], dtype=object),
            mapped_node=np.array([row[2] for row in export_rows], dtype=object),
            candidate_prob_sum=np.array([row[3] for row in export_rows], dtype=np.float32),
            mapped_prob_sum=np.array([row[4] for row in export_rows], dtype=np.float32),
            prob_sum_gap=np.array([row[5] for row in export_rows], dtype=np.float32),
            top_ann_distance=np.array([row[6] for row in export_rows], dtype=np.float32),
            mapped_ann_distance=np.array([row[7] for row in export_rows], dtype=np.float32),
        )
        with open(export_base_path + ".csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "window_index",
                    "candidate_node",
                    "mapped_node",
                    "candidate_prob_sum",
                    "mapped_prob_sum",
                    "prob_sum_gap",
                    "top_ann_distance",
                    "mapped_ann_distance",
                ]
            )
            writer.writerows(export_rows)

    candidate_windows.sort(key=lambda x: x[0], reverse=True)
    selected_nodes = [(node, start_pos) for _, node, start_pos in candidate_windows[:num_start_nodes]]
    return selected_nodes


def _sorted_residue_indices_desc(prob_row: np.ndarray) -> np.ndarray:
    return np.argsort(prob_row)[::-1]


def _iter_forward_transitions(
    graph,
    node: str,
    prob_row: np.ndarray,
    remaining_after_move: int,
    allow_soft_edges: bool,
    soft_edge_top_aas: int,
    soft_edge_requires_existing_target_node: bool,
    soft_min_confidence: float,
    soft_model_margin: float,
):
    real_edges = graph.get(node, {})
    yielded_nodes = set()
    best_real_conf = -np.inf

    for nxt, edge_score in real_edges.items():
        yielded_nodes.add(nxt)
        aa_idx = encode_residue(nxt[-1])
        best_real_conf = max(best_real_conf, float(prob_row[aa_idx]))
        yield nxt, float(edge_score), False

    if not allow_soft_edges or soft_edge_top_aas <= 0:
        return

    soft_added = 0
    for aa_idx in _sorted_residue_indices_desc(prob_row):
        conf = float(prob_row[int(aa_idx)])
        if conf < soft_min_confidence:
            break
        if real_edges and conf < best_real_conf + soft_model_margin:
            continue
        aa = AA[int(aa_idx)]
        nxt = node[1:] + aa
        if nxt in yielded_nodes:
            continue
        if soft_edge_requires_existing_target_node and nxt not in graph:
            continue
        if remaining_after_move > 0 and not graph.get(nxt):
            continue
        soft_added += 1
        yield nxt, 0.0, True
        if soft_added >= soft_edge_top_aas:
            break


def _iter_backward_transitions(
    graph,
    reverse_graph,
    node: str,
    prob_row: np.ndarray,
    remaining_after_move: int,
    allow_soft_edges: bool,
    soft_edge_top_aas: int,
    soft_edge_requires_existing_target_node: bool,
    soft_min_confidence: float,
    soft_model_margin: float,
):
    if reverse_graph is not None:
        incoming_edges = dict(reverse_graph.get(node, {}))
    else:
        incoming_edges = {}
        for prev_node in graph:
            if node in graph[prev_node]:
                incoming_edges[prev_node] = graph[prev_node][node]

    yielded_nodes = set()
    best_real_conf = -np.inf
    for prev_node, edge_score in incoming_edges.items():
        yielded_nodes.add(prev_node)
        aa_idx = encode_residue(prev_node[0])
        best_real_conf = max(best_real_conf, float(prob_row[aa_idx]))
        yield prev_node, float(edge_score), False

    if not allow_soft_edges or soft_edge_top_aas <= 0:
        return

    soft_added = 0
    for aa_idx in _sorted_residue_indices_desc(prob_row):
        conf = float(prob_row[int(aa_idx)])
        if conf < soft_min_confidence:
            break
        if incoming_edges and conf < best_real_conf + soft_model_margin:
            continue
        aa = AA[int(aa_idx)]
        prev_node = aa + node[:-1]
        if prev_node in yielded_nodes:
            continue
        if soft_edge_requires_existing_target_node and prev_node not in graph:
            continue
        if remaining_after_move > 0:
            if reverse_graph is not None:
                predecessor_edges = reverse_graph.get(prev_node, {})
                if not predecessor_edges:
                    continue
            else:
                has_predecessor = any(prev_node in graph[src] for src in graph)
                if not has_predecessor:
                    continue
        soft_added += 1
        yield prev_node, 0.0, True
        if soft_added >= soft_edge_top_aas:
            break


def _extend_sequence_other_ks_forward(
    current_seq: str,
    kmer_counts,
    primary_k,
    other_ks,
    other_k_bonus,
    count_clip: int | None,
    weight: float,
) -> float:
    bonus = 0.0
    if kmer_counts and other_ks:
        for k in other_ks:
            if k == primary_k or len(current_seq) < k:
                continue
            kmer_start = len(current_seq) - k
            kmer = current_seq[kmer_start:kmer_start + k]
            count = kmer_counts.get(k, {}).get(kmer, 0)
            if count > 0:
                bonus += weight * _count_reward(count, scale=other_k_bonus, count_clip=count_clip)
    return float(bonus)


def _extend_sequence_other_ks_backward(
    current_seq: str,
    kmer_counts,
    primary_k,
    other_ks,
    other_k_bonus,
    count_clip: int | None,
    weight: float,
) -> float:
    bonus = 0.0
    if kmer_counts and other_ks:
        for k in other_ks:
            if k == primary_k or len(current_seq) < k:
                continue
            kmer = current_seq[:k]
            count = kmer_counts.get(k, {}).get(kmer, 0)
            if count > 0:
                bonus += weight * _count_reward(count, scale=other_k_bonus, count_clip=count_clip)
    return float(bonus)


def _merge_decoding_metadata(*metadata_dicts: dict) -> dict:
    soft_positions = []
    synthetic_primary_kmers = []
    for metadata in metadata_dicts:
        soft_positions.extend(metadata.get("soft_edge_positions", []))
        synthetic_primary_kmers.extend(metadata.get("synthetic_primary_kmers", []))
    soft_positions = sorted({int(pos) for pos in soft_positions})
    synthetic_primary_kmers = list(dict.fromkeys(str(kmer) for kmer in synthetic_primary_kmers))
    return {
        "num_soft_edges": len(soft_positions),
        "soft_edge_positions": soft_positions,
        "synthetic_primary_kmers": synthetic_primary_kmers,
    }


def viterbi_decode_confidence_guided(
        graph,
        start_node,
        length,
        log_probs,
        kmer_counts=None,
        primary_k=None,
        other_ks=None,
        other_k_bonus=1.0,
        count_clip: int | None = None,
        num_final_seqs=5,
        beam_width=5,
        start_pos=None,
        reverse_graph=None,
        allow_soft_edges=False,
        soft_edge_penalty=1.5,
        soft_edge_reentry_bonus=0.15,
        soft_edge_top_aas=3,
        max_soft_edges_total=2,
        max_consecutive_soft_edges=1,
        soft_edge_requires_existing_target_node=True,
        soft_min_confidence=0.30,
        soft_model_margin=0.10,
    ):
    """
    Confidence-guided bi-directional Viterbi decoding:
    - Locks high-confidence start node residues.
    - Decodes both forward and backward directions from the start node.
    - Uses precomputed graph edge scores directly during search.
    - Beam search pruning is applied in both directions.
    - Returns full-length decoded sequences by concatenating backward path, start node, and forward path.
    """
    # Normalize log_probs to probabilities
    if log_probs.ndim == 3 and log_probs.shape[0] == 1:
        log_probs = log_probs.squeeze(0)
    exp_probs = np.exp(log_probs)
    probs = exp_probs / exp_probs.sum(axis=1, keepdims=True)

    k_minus_1 = len(start_node)
    total_length = length
    seq_len = probs.shape[0]

    # Determine start position for window
    if start_pos is None:
        start_pos = 0
    # How many residues before and after the start_node to decode?
    # Backward: up to start_pos residues (positions before start_node)
    # Forward: up to seq_len - (start_pos + k_minus_1) residues (positions after start_node)
    num_steps_bwd = start_pos
    num_steps_fwd = total_length - (start_pos + k_minus_1)
    logger.info(f"Bi-directional decoding: {total_length} residues, start node '{start_node}' at position {start_pos}.")
    logger.info(f"Forward decoding: {num_steps_fwd} residues to extend after start node.")
    dp_fwd = {(start_node, 0, 0): (0.0, "", {"soft_edge_positions": [], "synthetic_primary_kmers": []})}
    for t in range(num_steps_fwd):
        next_dp = {}
        for (node, soft_used, soft_streak), (score, path, metadata) in dp_fwd.items():
            if node not in graph:
                continue
            model_pos = start_pos + k_minus_1 + t
            if model_pos >= probs.shape[0]:
                continue
            remaining_after_move = num_steps_fwd - (t + 1)
            for nxt, edge_score, is_soft in _iter_forward_transitions(
                graph=graph,
                node=node,
                prob_row=probs[model_pos],
                remaining_after_move=remaining_after_move,
                allow_soft_edges=allow_soft_edges,
                soft_edge_top_aas=soft_edge_top_aas,
                soft_edge_requires_existing_target_node=soft_edge_requires_existing_target_node,
                soft_min_confidence=soft_min_confidence,
                soft_model_margin=soft_model_margin,
            ):
                aa = nxt[-1]
                aa_idx = _aa_index(aa)
                current_seq = start_node + path + aa
                conf = probs[model_pos, aa_idx]
                weight = 1.0 - conf
                nscore = score + weight * conf + edge_score
                if is_soft:
                    next_soft_used = soft_used + 1
                    next_soft_streak = soft_streak + 1
                    if next_soft_used > max_soft_edges_total:
                        continue
                    if next_soft_streak > max_consecutive_soft_edges:
                        continue
                    reentry_bonus = soft_edge_reentry_bonus * np.log1p(len(graph.get(nxt, {})))
                    nscore += -float(soft_edge_penalty) + float(reentry_bonus)
                else:
                    next_soft_used = soft_used
                    next_soft_streak = 0
                nscore += _extend_sequence_other_ks_forward(
                    current_seq=current_seq,
                    kmer_counts=kmer_counts,
                    primary_k=primary_k,
                    other_ks=other_ks,
                    other_k_bonus=other_k_bonus,
                    count_clip=count_clip,
                    weight=weight,
                )
                npath = path + aa
                next_metadata = {
                    "soft_edge_positions": list(metadata.get("soft_edge_positions", [])),
                    "synthetic_primary_kmers": list(metadata.get("synthetic_primary_kmers", [])),
                }
                if is_soft:
                    next_metadata["soft_edge_positions"].append(int(model_pos))
                    next_metadata["synthetic_primary_kmers"].append(node + aa)
                state_key = (nxt, next_soft_used, next_soft_streak)
                if state_key not in next_dp or nscore > next_dp[state_key][0]:
                    next_dp[state_key] = (nscore, npath, next_metadata)
        if not next_dp:
            logger.warning(f"No valid forward extensions at step {t+1}")
            break
        # Beam pruning
        sorted_states = sorted(next_dp.items(), key=lambda item: item[1][0], reverse=True)
        dp_fwd = dict(sorted_states[:beam_width])
        logger.info(f"Forward step {t+1}: {len(dp_fwd)} states retained after beam pruning")

    if not dp_fwd:
        logger.warning("No valid forward path found")
        return []

    # BACKWARD DECODING (from start_node backward)
    dp_bwd = {(start_node, 0, 0): (0.0, "", {"soft_edge_positions": [], "synthetic_primary_kmers": []})}
    logger.info(f"Backward decoding: {num_steps_bwd} residues to extend before start node.")
    if reverse_graph is None:
        logger.warning("No reverse graph provided; falling back to full predecessor scans.")
    for t in range(num_steps_bwd):
        next_dp = {}
        for (node, soft_used, soft_streak), (score, path, metadata) in dp_bwd.items():
            model_pos = start_pos - t - 1
            if model_pos < 0 or model_pos >= probs.shape[0]:
                continue
            remaining_after_move = num_steps_bwd - (t + 1)
            for prev_node, edge_score, is_soft in _iter_backward_transitions(
                graph=graph,
                reverse_graph=reverse_graph,
                node=node,
                prob_row=probs[model_pos],
                remaining_after_move=remaining_after_move,
                allow_soft_edges=allow_soft_edges,
                soft_edge_top_aas=soft_edge_top_aas,
                soft_edge_requires_existing_target_node=soft_edge_requires_existing_target_node,
                soft_min_confidence=soft_min_confidence,
                soft_model_margin=soft_model_margin,
            ):
                aa = prev_node[0]
                aa_idx = _aa_index(aa)
                current_seq = aa + path + start_node
                conf = probs[model_pos, aa_idx]
                weight = 1.0 - conf
                nscore = score + weight * conf + edge_score
                if is_soft:
                    next_soft_used = soft_used + 1
                    next_soft_streak = soft_streak + 1
                    if next_soft_used > max_soft_edges_total:
                        continue
                    if next_soft_streak > max_consecutive_soft_edges:
                        continue
                    indegree = len(reverse_graph.get(prev_node, {})) if reverse_graph is not None else 0
                    reentry_bonus = soft_edge_reentry_bonus * np.log1p(indegree)
                    nscore += -float(soft_edge_penalty) + float(reentry_bonus)
                else:
                    next_soft_used = soft_used
                    next_soft_streak = 0
                nscore += _extend_sequence_other_ks_backward(
                    current_seq=current_seq,
                    kmer_counts=kmer_counts,
                    primary_k=primary_k,
                    other_ks=other_ks,
                    other_k_bonus=other_k_bonus,
                    count_clip=count_clip,
                    weight=weight,
                )
                npath = aa + path
                next_metadata = {
                    "soft_edge_positions": list(metadata.get("soft_edge_positions", [])),
                    "synthetic_primary_kmers": list(metadata.get("synthetic_primary_kmers", [])),
                }
                if is_soft:
                    next_metadata["soft_edge_positions"].append(int(model_pos))
                    next_metadata["synthetic_primary_kmers"].append(aa + node)
                state_key = (prev_node, next_soft_used, next_soft_streak)
                if state_key not in next_dp or nscore > next_dp[state_key][0]:
                    next_dp[state_key] = (nscore, npath, next_metadata)
        if not next_dp:
            logger.warning(f"No valid backward extensions at step {t+1}")
            break
        # Beam pruning
        sorted_states = sorted(next_dp.items(), key=lambda item: item[1][0], reverse=True)
        dp_bwd = dict(sorted_states[:beam_width])
        logger.info(f"Backward step {t+1}: {len(dp_bwd)} states retained after beam pruning")

    if not dp_bwd:
        logger.warning("No valid backward path found")
        return []

    # Combine forward and backward paths for full sequences
    # For each combination of backward and forward beam, concatenate: backward_path + start_node + forward_path
    top_sequences = []
    sorted_bwd = sorted(dp_bwd.items(), key=lambda item: item[1][0], reverse=True)
    sorted_fwd = sorted(dp_fwd.items(), key=lambda item: item[1][0], reverse=True)
    # For scoring: sum backward and forward scores, subtract one time start_node's model score (to avoid double-counting)
    combined = []
    for (_bwd_node, _bwd_soft_used, _bwd_soft_streak), (bwd_score, bwd_path, bwd_metadata) in sorted_bwd[:beam_width]:
        for (_fwd_node, _fwd_soft_used, _fwd_soft_streak), (fwd_score, fwd_path, fwd_metadata) in sorted_fwd[:beam_width]:
            # Full sequence: bwd_path + start_node + fwd_path
            full_seq = bwd_path + start_node + fwd_path
            # Estimate total score (sum), but subtract model contribution for start_node if wanted
            total_score = bwd_score + fwd_score
            combined.append((full_seq, total_score, _merge_decoding_metadata(bwd_metadata, fwd_metadata)))
    # Sort and return top N
    combined.sort(key=lambda x: x[1], reverse=True)
    seen_sequences = {}
    for full_seq, score, metadata in combined:
        if full_seq not in seen_sequences or score > seen_sequences[full_seq][0]:
            seen_sequences[full_seq] = (score, metadata)
    for i, (full_seq, (score, metadata)) in enumerate(list(seen_sequences.items())[:num_final_seqs], 1):
        logger.info(
            "Decoded sequence %s: %s | score = %.4f (start_node=%s | start_pos=%s | num_soft_edges=%s)",
            i,
            full_seq,
            score,
            start_node,
            start_pos,
            metadata.get("num_soft_edges", 0),
        )
        top_sequences.append((full_seq, score, start_node, start_pos, metadata))
    return top_sequences
