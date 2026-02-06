"""NTU RGB+D skeleton graph structure.

The NTU RGB+D skeleton has 25 joints with the following structure:
    
    Joint Index (1-based):
    1: Base of spine
    2: Middle of spine
    3: Neck
    4: Head
    5: Left shoulder
    6: Left elbow
    7: Left wrist
    8: Left hand
    9: Right shoulder
    10: Right elbow
    11: Right wrist
    12: Right hand
    13: Left hip
    14: Left knee
    15: Left ankle
    16: Left foot
    17: Right hip
    18: Right knee
    19: Right ankle
    20: Right foot
    21: Spine (center)
    22: Tip of left hand
    23: Left thumb
    24: Tip of right hand
    25: Right thumb
"""

from typing import Optional

import numpy as np

from . import tools

# Number of joints in NTU skeleton
num_node = 25

# Self-loop connections (0-indexed)
self_link = [(i, i) for i in range(num_node)]

# Bone connections (1-indexed in original NTU format)
inward_ori_index = [
    (1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6),
    (8, 7), (9, 21), (10, 9), (11, 10), (12, 11), (13, 1),
    (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
    (20, 19), (22, 8), (23, 8), (24, 12), (25, 12)
]

# Convert to 0-indexed
inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward


class Graph:
    """NTU RGB+D skeleton graph.
    
    This class builds the adjacency matrix for the NTU skeleton graph
    with support for different labeling modes:
        - 'spatial': Standard spatial graph with self, inward, outward partitions
        - 'spatial_ensemble': Multiple copies of spatial graph
        - 'virtual_ensemble': Graph with additional virtual hyper-nodes
    
    Args:
        hyper_joints: Number of virtual hyper-joints to add (for virtual_ensemble mode)
        labeling_mode: Graph construction mode
            - 'spatial': (3, 25, 25) adjacency for [self, inward, outward]
            - 'spatial_ensemble': (nums, 25, 25) repeated adjacency
            - 'virtual_ensemble': (nums, 25+hyper_joints, 25+hyper_joints) with virtual nodes
    
    Attributes:
        num_node: Number of joints (25)
        self_link: Self-loop edge list
        inward: Inward edge list (child to parent)
        outward: Outward edge list (parent to child)
        neighbor: All neighbor edges
        A: Adjacency matrix/tensor
    """
    
    def __init__(self, hyper_joints: int = 0, labeling_mode: str = 'spatial'):
        self.num_node = num_node
        self.self_link = self_link
        self.inward = inward
        self.outward = outward
        self.neighbor = neighbor
        self.hyper_joints = hyper_joints
        self.A = self.get_adjacency_matrix(labeling_mode)

    def get_adjacency_matrix(self, labeling_mode: Optional[str] = None) -> np.ndarray:
        """Build adjacency matrix based on labeling mode.
        
        Args:
            labeling_mode: One of 'spatial', 'spatial_ensemble', 'virtual_ensemble'
            
        Returns:
            Adjacency matrix/tensor
        """
        if labeling_mode is None:
            return self.A
        
        if labeling_mode == 'spatial':
            A = tools.get_spatial_graph(num_node, self_link, inward, outward)
        elif labeling_mode == 'spatial_ensemble':
            A = tools.get_spatial_graph_ensemble(num_node, self_link, inward, outward, 8)
        elif labeling_mode == 'virtual_ensemble':
            A = tools.get_virtual_graph_ensemble(
                num_node, self_link, inward, outward, self.hyper_joints, 8
            )
        else:
            raise ValueError(f"Unknown labeling mode: {labeling_mode}")
        
        return A


if __name__ == '__main__':
    # Test graph construction
    g = Graph(labeling_mode='spatial')
    print(f"Spatial graph shape: {g.A.shape}")
    
    g_ensemble = Graph(labeling_mode='spatial_ensemble')
    print(f"Spatial ensemble shape: {g_ensemble.A.shape}")
    
    g_virtual = Graph(hyper_joints=3, labeling_mode='virtual_ensemble')
    print(f"Virtual ensemble shape: {g_virtual.A.shape}")
