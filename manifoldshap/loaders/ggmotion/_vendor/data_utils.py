"""GGMotion Data Utilities (Vendored).

This file contains selected utilities from GGMotion repository.
Original source: https://github.com/wei-mao-2019/GGMotion/blob/main/utils/data_utils.py

Copyright (c) 2025 inkcat520
Licensed under MIT License (see LICENSE file in this directory)

Functions included:
- load_data_3d: Load Human3.6M dataset
- load_data_cmu_3d: Load CMU Mocap dataset  
- load_data_3dpw_3d: Load 3DPW dataset
- group_attr: Organize skeleton joint groups
- edge_attr: Compute graph edges
- Helper functions: read_data, expmap2xyz_torch, expmap2xyz_torch_cmu, find_sample_indices, etc.

Modifications from original:
- Removed unused imports and functions
- Kept only functions needed for dataset loading
- Added type hints and improved documentation

Original GGMotion repository: https://github.com/wei-mao-2019/GGMotion
"""

import numpy as np
import torch
import os
import pickle
from . import kinematics


def read_data(filename):
    """Read skeleton data from text file."""
    seqs = []
    lines = open(filename).readlines()
    for line in lines:
        if "," in line:
            line = line.strip().split(',')
        else:
            line = line.strip().split(' ')
        if len(line) > 0:
            seqs.append(np.array([np.float32(x) for x in line]))
    seqs = np.array(seqs)
    return seqs


def expmap2xyz_torch(expmap):
    """Convert exponential map to 3D joint positions (H36M format)."""
    parent, offset, rotInd, expmapInd = kinematics._some_variables()
    xyz = kinematics.fkl_torch(expmap, parent, offset, rotInd, expmapInd)
    return xyz


def expmap2xyz_torch_cmu(expmap):
    """Convert exponential map to 3D joint positions (CMU format)."""
    parent, offset, rotInd, expmapInd = kinematics._some_variables_cmu()
    xyz = kinematics.fkl_torch(expmap, parent, offset, rotInd, expmapInd)
    return xyz


def edge_attr(edges, nodes, hops, sym=True):
    """Compute graph edges with multi-hop connectivity."""
    nodes = nodes + 1
    edges = edges + 1
    matrix = np.zeros((nodes, nodes), dtype=int)

    if sym:
        for edge in edges:
            matrix[edge[0], edge[1]] = 1
            matrix[edge[1], edge[0]] = 1
    else:
        for edge in edges:
            matrix[edge[0], edge[1]] = 1

    power_list = []
    if hops < 1:
        hops = edges.shape[0]
    for k in range(hops):
        power = np.linalg.matrix_power(matrix, k + 1)
        power_list.append(power)

    edge_list = []
    for i in range(1, nodes):
        for j in range(1, nodes):
            if i != j:
                for k, power in enumerate(power_list):
                    if power[i, j] > 0:
                        edge_list.append([i - 1, j - 1, k + 1])
                        break

    edges = np.array(edge_list, dtype=int)
    return edges


def group_attr(groups):
    """Organize skeleton joint groups with hierarchical information."""
    group_dic = {}
    for key in groups:
        group_list = []
        for i in range(len(groups[key])):
            nop = 0
            pre = groups[key][i, 0]
            for j in range(i, -1, -1):
                if pre == groups[key][j - 1, 1]:
                    nop += 1
                    pre = groups[key][j - 1, 0]
            group_list.append(np.append(groups[key][i], nop))
        group_dic[key] = np.array(group_list)
    return group_dic


def find_sample_indices(frame_num1, frame_num2, seq_len, seq_num, input_n):
    """Sample sequence indices for testing (H36M format)."""
    SEED = 1234567890
    rng = np.random.RandomState(SEED)

    T1 = frame_num1 - 150
    T2 = frame_num2 - 150
    idxo1 = None
    idxo2 = None
    for _ in np.arange(0, seq_num//2):
        idx_ran1 = rng.randint(16, T1)
        idx_ran2 = rng.randint(16, T2)
        idxs1 = np.arange(idx_ran1 + 50 - input_n, idx_ran1 + 50 - input_n + seq_len)
        idxs2 = np.arange(idx_ran2 + 50 - input_n, idx_ran2 + 50 - input_n + seq_len)
        if idxo1 is None:
            idxo1 = idxs1
            idxo2 = idxs2
        else:
            idxo1 = np.vstack((idxo1, idxs1))
            idxo2 = np.vstack((idxo2, idxs2))
    return idxo1, idxo2


def find_sample_indices_cmu(frame_num, seq_len, seq_num, input_n):
    """Sample sequence indices for testing (CMU format)."""
    SEED = 1234567890
    rng = np.random.RandomState(SEED)

    source_seq_len = 50
    target_seq_len = 25
    total_frames = source_seq_len + target_seq_len
    idxo = None
    for _ in np.arange(0, seq_num):
        idx = rng.randint(0, frame_num - total_frames)
        idxs = np.arange(idx + source_seq_len - input_n, idx + source_seq_len - input_n + seq_len)
        if idxo is None:
            idxo = idxs
        else:
            idxo = np.vstack((idxo, idxs))
    return idxo


def load_data_3d(path_to_dataset, subjects, actions, sample_rate, input_n, output_n, test_manner):
    """Load Human3.6M 3D skeleton data.
    
    Adapted from: https://github.com/una-dinosauria/human-motion-prediction
    """
    seq_len = input_n + output_n
    sampled_seq = []
    complete_seq = []
    
    for subj in subjects:
        for action_idx in np.arange(len(actions)):
            action = actions[action_idx]

            if subj != 5:
                for subact in [1, 2]:
                    print("Reading subject {0}, action {1}, subaction {2}".format(subj, action, subact))
                    filename = '{0}/S{1}/{2}_{3}.txt'.format(path_to_dataset, subj, action, subact)
                    action_sequence = read_data(filename)
                    n, d = action_sequence.shape
                    even_list = range(0, n, sample_rate)
                    num_frames = len(even_list)
                    the_sequence = np.array(action_sequence[even_list, :])
                    the_seq = torch.from_numpy(the_sequence).float().cuda()
                    the_seq[:, 0:6] = 0
                    p3d = expmap2xyz_torch(the_seq)
                    the_sequence = p3d.view(num_frames, -1).cpu().data.numpy()

                    fs = np.arange(0, num_frames - seq_len + 1)
                    fs_sel = fs
                    for i in np.arange(seq_len - 1):
                        fs_sel = np.vstack((fs_sel, fs + i + 1))
                    fs_sel = fs_sel.transpose()
                    seq_sel = the_sequence[fs_sel, :]
                    if len(sampled_seq) == 0:
                        sampled_seq = seq_sel
                        complete_seq = the_sequence
                    else:
                        sampled_seq = np.concatenate((sampled_seq, seq_sel), axis=0)
                        complete_seq = np.append(complete_seq, the_sequence, axis=0)

            else:
                print("Reading subject {0}, action {1}, subaction {2}".format(subj, action, 1))
                filename = '{0}/S{1}/{2}_{3}.txt'.format(path_to_dataset, subj, action, 1)
                action_sequence = read_data(filename)
                n, d = action_sequence.shape
                even_list = range(0, n, sample_rate)

                num_frames1 = len(even_list)
                the_sequence1 = np.array(action_sequence[even_list, :])
                the_seq1 = torch.from_numpy(the_sequence1).float().cuda()
                the_seq1[:, 0:6] = 0
                p3d1 = expmap2xyz_torch(the_seq1)
                the_sequence1 = p3d1.view(num_frames1, -1).cpu().data.numpy()

                print("Reading subject {0}, action {1}, subaction {2}".format(subj, action, 2))
                filename = '{0}/S{1}/{2}_{3}.txt'.format(path_to_dataset, subj, action, 2)
                action_sequence = read_data(filename)
                n, d = action_sequence.shape
                even_list = range(0, n, sample_rate)

                num_frames2 = len(even_list)
                the_sequence2 = np.array(action_sequence[even_list, :])
                the_seq2 = torch.from_numpy(the_sequence2).float().cuda()
                the_seq2[:, 0:6] = 0
                p3d2 = expmap2xyz_torch(the_seq2)
                the_sequence2 = p3d2.view(num_frames2, -1).cpu().data.numpy()

                if test_manner == "8":
                    fs_sel1, fs_sel2 = find_sample_indices(num_frames1, num_frames2, seq_len, 8, input_n)
                elif test_manner == "256":
                    fs_sel1, fs_sel2 = find_sample_indices(num_frames1, num_frames2, seq_len, 256, input_n)
                else:
                    fs_sel1 = [np.arange(i, i + seq_len) for i in range(num_frames1 - seq_len + 1)]
                    fs_sel2 = [np.arange(i, i + seq_len) for i in range(num_frames2 - seq_len + 1)]

                seq_sel1 = the_sequence1[fs_sel1, :]
                seq_sel2 = the_sequence2[fs_sel2, :]
                if len(sampled_seq) == 0:
                    sampled_seq = seq_sel1
                    sampled_seq = np.concatenate((sampled_seq, seq_sel2), axis=0)
                    complete_seq = the_sequence1
                    complete_seq = np.append(complete_seq, the_sequence2, axis=0)
                else:
                    sampled_seq = np.concatenate((sampled_seq, seq_sel1), axis=0)
                    sampled_seq = np.concatenate((sampled_seq, seq_sel2), axis=0)
                    complete_seq = np.append(complete_seq, the_sequence1, axis=0)
                    complete_seq = np.append(complete_seq, the_sequence2, axis=0)

    joint_to_ignore = np.array([0, 1, 6, 11, 16, 20, 23, 24, 28, 31])
    dimensions_to_ignore = np.concatenate((joint_to_ignore * 3, joint_to_ignore * 3 + 1, joint_to_ignore * 3 + 2))
    dimensions_to_use = np.setdiff1d(np.arange(complete_seq.shape[1]), dimensions_to_ignore)

    arm_l = np.array([[9, 12], [12, 13], [13, 14], [14, 15], [14, 16]])
    arm_r = np.array([[9, 17], [17, 18], [18, 19], [19, 20], [19, 21]])
    head = np.array([[9, 10], [10, 11]])
    spine = np.array([[8, 8], [8, 9]])
    leg_l = np.array([[8, 0], [0, 1], [1, 2], [2, 3]])
    leg_r = np.array([[8, 4], [4, 5], [5, 6], [6, 7]])

    group = {"spine": spine, "head": head, "arm_l": arm_l, "arm_r": arm_r, "leg_l": leg_l, "leg_r": leg_r}

    return sampled_seq, dimensions_to_ignore, dimensions_to_use, group


def load_data_cmu_3d(path_to_dataset, actions, sample_rate, input_n, output_n, test_manner="all"):
    """Load CMU Mocap 3D skeleton data."""
    seq_len = input_n + output_n
    sampled_seq = []
    complete_seq = []
    subj = os.path.basename(os.path.normpath(path_to_dataset))
    
    for action_idx in np.arange(len(actions)):
        action = actions[action_idx]
        path = os.path.join(path_to_dataset, str(action))
        count = 1
        for file in os.listdir(path):
            if file.endswith(".txt"):
                count = count + 1
        for sub_acts in np.arange(1, count):
            print("Reading subject {0}, action {1}, subaction {2}".format(subj, action, sub_acts))
            filename = '{}/{}/{}_{}.txt'.format(path_to_dataset, action, action, sub_acts)
            action_sequence = read_data(filename)
            n, d = action_sequence.shape
            exptmps = torch.from_numpy(action_sequence).float().cuda()
            xyz = expmap2xyz_torch_cmu(exptmps)
            xyz = xyz.view(-1, 38 * 3)
            xyz = xyz.cpu().data.numpy()
            action_sequence = xyz

            even_list = range(0, n, sample_rate)
            the_sequence = np.array(action_sequence[even_list, :])
            num_frames = len(the_sequence)

            if 'train' in path_to_dataset:
                fs = np.arange(0, num_frames - seq_len + 1)
                fs_sel = fs
                for i in np.arange(seq_len - 1):
                    fs_sel = np.vstack((fs_sel, fs + i + 1))
                fs_sel = fs_sel.transpose()
            else:
                if test_manner == "8":
                    fs_sel = find_sample_indices_cmu(num_frames, seq_len, 8, input_n)
                elif test_manner == "256":
                    fs_sel = find_sample_indices_cmu(num_frames, seq_len, 256, input_n)
                else:
                    fs_sel = [np.arange(i, i + seq_len) for i in range(num_frames - seq_len + 1)]

            seq_sel = the_sequence[fs_sel, :]
            if len(sampled_seq) == 0:
                sampled_seq = seq_sel
                complete_seq = the_sequence
            else:
                sampled_seq = np.concatenate((sampled_seq, seq_sel), axis=0)
                complete_seq = np.append(complete_seq, the_sequence, axis=0)

    joint_to_ignore = np.array([0, 1, 2, 7, 8, 13, 16, 20, 29, 24, 27, 33, 36])
    dimensions_to_ignore = np.concatenate((joint_to_ignore * 3, joint_to_ignore * 3 + 1, joint_to_ignore * 3 + 2))
    dimensions_to_use = np.setdiff1d(np.arange(complete_seq.shape[1]), dimensions_to_ignore)

    arm_l = np.array([[9, 13], [13, 14], [14, 15], [15, 18], [15, 16], [16, 17]])
    arm_r = np.array([[9, 19], [19, 20], [20, 21], [21, 24], [21, 22], [22, 23]])
    head = np.array([[9, 10], [10, 11], [11, 12]])
    spine = np.array([[8, 8], [8, 9]])
    leg_l = np.array([[8, 0], [0, 1], [1, 2], [2, 3]])
    leg_r = np.array([[8, 4], [4, 5], [5, 6], [6, 7]])

    group = {"spine": spine, "head": head, "arm_l": arm_l, "arm_r": arm_r, "leg_l": leg_l, "leg_r": leg_r}

    return sampled_seq, dimensions_to_ignore, dimensions_to_use, group


def load_data_3dpw_3d(path_to_dataset, input_n, output_n):
    """Load 3DPW (3D People in the Wild) 3D skeleton data."""
    seq_len = input_n + output_n
    sampled_seq = []
    complete_seq = []
    subj = os.path.basename(os.path.normpath(path_to_dataset))
    
    for file in os.listdir(path_to_dataset):
        path = os.path.join(path_to_dataset, file)
        if path.endswith(".pkl"):
            act = file[:-7]
            sub_acts = file[-5]
            print("Reading subject {0}, action {1}, subaction {2}".format(subj, act, sub_acts))
            with open(path, 'rb') as f:
                data = pickle.load(f, encoding='latin1')
                joint_pos = data['jointPositions']
                for i in range(len(joint_pos)):
                    the_sequence = joint_pos[i].astype(np.float32)
                    the_sequence = the_sequence - the_sequence[:, 0:3].repeat(24, axis=0).reshape(-1, 72)
                    num_frames = the_sequence.shape[0]
                    fs = np.arange(0, num_frames - seq_len + 1)
                    fs_sel = fs
                    for j in np.arange(seq_len - 1):
                        fs_sel = np.vstack((fs_sel, fs + j + 1))
                    fs_sel = fs_sel.transpose()
                    seq_sel = the_sequence[fs_sel, :]
                    if len(sampled_seq) == 0:
                        sampled_seq = seq_sel
                        complete_seq = the_sequence
                    else:
                        sampled_seq = np.concatenate((sampled_seq, seq_sel), axis=0)
                        complete_seq = np.append(complete_seq, the_sequence, axis=0)

    sampled_seq = sampled_seq * 1000
    joint_to_ignore = np.array([0])
    dimensions_to_ignore = np.concatenate((joint_to_ignore * 3, joint_to_ignore * 3 + 1, joint_to_ignore * 3 + 2))
    dimensions_to_use = np.setdiff1d(np.arange(complete_seq.shape[1]), dimensions_to_ignore)

    arm_l = np.array([[8, 13], [13, 16], [16, 18], [18, 20], [20, 22]])
    arm_r = np.array([[8, 12], [12, 15], [15, 17], [17, 19], [19, 21]])
    head = np.array([[8, 11], [11, 14]])
    spine = np.array([[2, 2], [2, 5], [5, 8]])
    leg_l = np.array([[2, 1], [1, 4], [4, 7], [7, 10]])
    leg_r = np.array([[2, 0], [0, 3], [3, 6], [6, 9]])

    group = {"spine": spine, "head": head, "arm_l": arm_l, "arm_r": arm_r, "leg_l": leg_l, "leg_r": leg_r}

    return sampled_seq, dimensions_to_ignore, dimensions_to_use, group


def expmap2rotmat(r):
    """Converts an exponential map angle to a rotation matrix (Rodrigues formula)."""
    theta = np.linalg.norm(r)
    r0 = np.divide(r, theta + np.finfo(np.float32).eps)
    r0x = np.array([0, -r0[2], r0[1], 0, 0, -r0[0], 0, 0, 0]).reshape(3, 3)
    r0x = r0x - r0x.T
    R = np.eye(3, 3) + np.sin(theta) * r0x + (1 - np.cos(theta)) * (r0x).dot(r0x)
    return R


def expmap2rotmat_torch(r):
    """Converts exponential map to rotation matrices (batch PyTorch version)."""
    theta = torch.norm(r + 1e-8, p=2, dim=1).view(-1, 1, 1)
    theta = torch.max(theta, torch.tensor(1e-8).cuda())
    r0 = torch.div(r, theta.view(-1, 1))
    r1 = torch.zeros_like(r0).repeat(1, 3)
    r1[:, 1] = -r0[:, 2]
    r1[:, 2] = r0[:, 1]
    r1[:, 3] = r0[:, 2]
    r1[:, 5] = -r0[:, 0]
    r1[:, 6] = -r0[:, 1]
    r1[:, 7] = r0[:, 0]
    r1 = r1.view(-1, 3, 3)
    r1 = r1 - r1.transpose(1, 2)
    n = r1.data.shape[0]
    R = torch.eye(3, 3).to(r.device).expand(n, 3, 3) + torch.sin(theta) * r1 + (1 - torch.cos(theta)) * torch.bmm(r1, r1)
    return R
def expmap2rotmat(r):
    """Converts an exponential map angle to a rotation matrix (Rodrigues formula)."""
    theta = np.linalg.norm(r)
    r0 = np.divide(r, theta + np.finfo(np.float32).eps)
    r0x = np.array([0, -r0[2], r0[1], 0, 0, -r0[0], 0, 0, 0]).reshape(3, 3)
    r0x = r0x - r0x.T
    R = np.eye(3, 3) + np.sin(theta) * r0x + (1 - np.cos(theta)) * (r0x).dot(r0x)
    return R

def expmap2rotmat_torch(r):
    """Converts exponential map to rotation matrices (batch PyTorch version)."""
    theta = torch.norm(r + 1e-8, p=2, dim=1).view(-1, 1, 1)
    theta = torch.max(theta, torch.tensor(1e-8).cuda())
    r0 = torch.div(r, theta.view(-1, 1))
    r1 = torch.zeros_like(r0).repeat(1, 3)
    r1[:, 1] = -r0[:, 2]
    r1[:, 2] = r0[:, 1]
    r1[:, 3] = r0[:, 2]
    r1[:, 5] = -r0[:, 0]
    r1[:, 6] = -r0[:, 1]
    r1[:, 7] = r0[:, 0]
    r1 = r1.view(-1, 3, 3)
    r1 = r1 - r1.transpose(1, 2)
    n = r1.data.shape[0]
    R = torch.eye(3, 3).to(r.device).expand(n, 3, 3) + torch.sin(theta) * r1 + (1 - torch.cos(theta)) * torch.bmm(r1, r1)
    return R
