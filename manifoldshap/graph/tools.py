"""Graph construction and manipulation utilities for skeleton graphs.

This module provides utilities for building adjacency matrices and
graph representations for skeleton-based action recognition.
"""

from typing import List, Tuple

import numpy as np


def get_sgp_mat(num_in: int, num_out: int, link: List[Tuple[int, int]]) -> np.ndarray:
    """Build a sparse graph projection matrix.
    
    Args:
        num_in: Number of input nodes
        num_out: Number of output nodes
        link: List of (source, target) edge tuples
        
    Returns:
        Normalized adjacency matrix of shape (num_in, num_out)
    """
    A = np.zeros((num_in, num_out))
    for i, j in link:
        A[i, j] = 1
    A_norm = A / np.sum(A, axis=0, keepdims=True)
    return A_norm


def edge2mat(link: List[Tuple[int, int]], num_node: int) -> np.ndarray:
    """Convert edge list to adjacency matrix.
    
    Args:
        link: List of (source, target) edge tuples
        num_node: Number of nodes
        
    Returns:
        Adjacency matrix of shape (num_node, num_node)
    """
    A = np.zeros((num_node, num_node))
    for i, j in link:
        A[j, i] = 1
    return A


def get_k_scale_graph(scale: int, A: np.ndarray) -> np.ndarray:
    """Get k-scale graph by computing k-hop adjacency.
    
    Args:
        scale: Number of hops
        A: Base adjacency matrix
        
    Returns:
        K-scale adjacency matrix (nodes connected within k hops)
    """
    if scale == 1:
        return A
    An = np.zeros_like(A)
    A_power = np.eye(A.shape[0])
    for k in range(scale):
        A_power = A_power @ A
        An += A_power
    An[An > 0] = 1
    return An


def normalize_digraph(A: np.ndarray) -> np.ndarray:
    """Normalize directed graph adjacency matrix.
    
    Uses column-wise normalization (normalizing by in-degree).
    
    Args:
        A: Adjacency matrix
        
    Returns:
        Normalized adjacency matrix
    """
    Dl = np.sum(A, 0)
    h, w = A.shape
    Dn = np.zeros((w, w))
    for i in range(w):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD


def get_spatial_graph_ensemble(
    num_node: int,
    self_link: List[Tuple[int, int]],
    inward: List[Tuple[int, int]],
    outward: List[Tuple[int, int]],
    nums: int
) -> np.ndarray:
    """Build ensemble of spatial graph adjacency matrices.
    
    Args:
        num_node: Number of nodes
        self_link: Self-loop edges
        inward: Inward edges (child to parent)
        outward: Outward edges (parent to child)
        nums: Number of ensemble copies
        
    Returns:
        Adjacency tensor of shape (nums, num_node, num_node)
    """
    I = edge2mat(self_link, num_node)
    In = edge2mat(inward, num_node)
    Out = edge2mat(outward, num_node)
    A = I + In + Out
    A = np.repeat(A[np.newaxis, :], nums, axis=0)
    return A


def get_virtual_graph_ensemble(
    num_node: int,
    self_link: List[Tuple[int, int]],
    inward: List[Tuple[int, int]],
    outward: List[Tuple[int, int]],
    virtual: int,
    nums: int
) -> np.ndarray:
    """Build ensemble of virtual graph adjacency matrices with extra virtual nodes.
    
    Virtual nodes are added that connect to all physical nodes, enabling
    global information aggregation.
    
    Args:
        num_node: Number of physical nodes
        self_link: Self-loop edges
        inward: Inward edges
        outward: Outward edges
        virtual: Number of virtual nodes to add
        nums: Number of ensemble copies
        
    Returns:
        Adjacency tensor of shape (nums, num_node+virtual, num_node+virtual)
    """
    I = np.pad(edge2mat(self_link, num_node), ((0, virtual), (0, virtual)))
    In = np.pad(edge2mat(inward, num_node), ((0, virtual), (0, virtual)))
    Out = np.pad(edge2mat(outward, num_node), ((0, virtual), (0, virtual)))
    
    # Add virtual node connections
    for i in range(virtual):
        I[num_node + i, num_node + i] = 1
        In[:num_node, num_node + i] = 1
        Out[num_node + i, :num_node] = 1
    
    A = I + In + Out
    A = np.repeat(A[np.newaxis, :], nums, axis=0)
    return A


def get_spatial_graph(
    num_node: int,
    self_link: List[Tuple[int, int]],
    inward: List[Tuple[int, int]],
    outward: List[Tuple[int, int]]
) -> np.ndarray:
    """Build spatial graph with separate adjacency matrices for self, inward, outward.
    
    Args:
        num_node: Number of nodes
        self_link: Self-loop edges
        inward: Inward edges
        outward: Outward edges
        
    Returns:
        Adjacency tensor of shape (3, num_node, num_node) for [self, inward, outward]
    """
    I = edge2mat(self_link, num_node)
    In = edge2mat(inward, num_node)
    Out = edge2mat(outward, num_node)
    A = np.stack((I, In, Out))
    return A


def normalize_adjacency_matrix(A: np.ndarray) -> np.ndarray:
    """Symmetric normalization of adjacency matrix.
    
    Computes D^{-1/2} A D^{-1/2} where D is the degree matrix.
    
    Args:
        A: Adjacency matrix
        
    Returns:
        Normalized adjacency matrix
    """
    node_degrees = A.sum(-1)
    degs_inv_sqrt = np.power(node_degrees, -0.5)
    norm_degs_matrix = np.eye(len(node_degrees)) * degs_inv_sqrt
    return (norm_degs_matrix @ A @ norm_degs_matrix).astype(np.float32)


def k_adjacency(
    A: np.ndarray,
    k: int,
    with_self: bool = False,
    self_factor: float = 1
) -> np.ndarray:
    """Compute k-hop adjacency matrix.
    
    Returns nodes that are exactly k hops away.
    
    Args:
        A: Base adjacency matrix
        k: Number of hops
        with_self: If True, add self-loops
        self_factor: Weight for self-loops
        
    Returns:
        K-hop adjacency matrix
    """
    assert isinstance(A, np.ndarray)
    I = np.eye(len(A), dtype=A.dtype)
    if k == 0:
        return I
    Ak = np.minimum(np.linalg.matrix_power(A + I, k), 1) \
         - np.minimum(np.linalg.matrix_power(A + I, k - 1), 1)
    if with_self:
        Ak += (self_factor * I)
    return Ak


def get_multiscale_spatial_graph(
    num_node: int,
    self_link: List[Tuple[int, int]],
    inward: List[Tuple[int, int]],
    outward: List[Tuple[int, int]]
) -> np.ndarray:
    """Build multiscale spatial graph with 1-hop and 2-hop adjacencies.
    
    Args:
        num_node: Number of nodes
        self_link: Self-loop edges
        inward: Inward edges
        outward: Outward edges
        
    Returns:
        Adjacency tensor of shape (5, num_node, num_node) for 
        [self, inward_1hop, outward_1hop, inward_2hop, outward_2hop]
    """
    I = edge2mat(self_link, num_node)
    A1 = edge2mat(inward, num_node)
    A2 = edge2mat(outward, num_node)
    A3 = k_adjacency(A1, 2)
    A4 = k_adjacency(A2, 2)
    A1 = normalize_digraph(A1)
    A2 = normalize_digraph(A2)
    A3 = normalize_digraph(A3)
    A4 = normalize_digraph(A4)
    A = np.stack((I, A1, A2, A3, A4))
    return A


def get_uniform_graph(
    num_node: int,
    self_link: List[Tuple[int, int]],
    neighbor: List[Tuple[int, int]]
) -> np.ndarray:
    """Build uniform graph with normalized adjacency.
    
    Args:
        num_node: Number of nodes
        self_link: Self-loop edges
        neighbor: Neighbor edges (both directions)
        
    Returns:
        Normalized adjacency matrix
    """
    A = normalize_digraph(edge2mat(neighbor + self_link, num_node))
    return A
