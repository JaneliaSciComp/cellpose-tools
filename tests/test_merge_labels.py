import numpy as np
import pytest

from segmentation.distributed_cellpose import (
    _apply_new_labeling,
    _block_faces,
    _determine_merge_relabeling,
    _merge_all_boxes,
    _shrink_labels,
)


def _split_into_blocks(labels, blocksize, id_multiplier=1000):
    """Split a labels volume into blocks, giving each block globally unique ids."""
    nblocks = [int(np.ceil(s / b)) for s, b in zip(labels.shape, blocksize)]
    block_indices, faces, all_ids = [], [], []
    for block_index in np.ndindex(*nblocks):
        sl = tuple(
            slice(i * b, min((i + 1) * b, s))
            for i, b, s in zip(block_index, blocksize, labels.shape)
        )
        block = labels[sl].astype(np.uint32)
        offset = (np.ravel_multi_index(block_index, nblocks) + 1) * id_multiplier
        block = np.where(block > 0, block + offset, 0).astype(np.uint32)
        block_indices.append(block_index)
        faces.append(_block_faces(block))
        ids = np.unique(block)
        all_ids.append(ids[ids > 0])
    return block_indices, faces, np.concatenate(all_ids)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 7), (1, 7, 1), (1, 2, 1)])
def test_shrink_labels_degenerate_planes(shape):
    plane = np.full(shape, 5, dtype=np.uint32)
    shrunk = _shrink_labels(plane, 0, 1.0)
    assert shrunk.shape == plane.shape


def test_shrink_labels_regular_plane_matches_original_behavior():
    plane = np.zeros((1, 20, 20), dtype=np.uint32)
    plane[0, 2:12, 3:15] = 7
    plane[0, 12:19, 3:15] = 9
    shrunk = _shrink_labels(plane, 0, 1.0)

    # original implementation for full 2D planes
    p = plane.squeeze()
    gradmag = np.linalg.norm(np.gradient(p), axis=0)
    expected = np.copy(p)
    expected[gradmag > 0] = 0
    d = __import__("scipy").ndimage.distance_transform_edt(expected)
    expected[d <= 1.0] = 0

    np.testing.assert_array_equal(shrunk, expected.reshape(plane.shape))


def test_merge_with_one_voxel_edge_blocks():
    # 2*8+1 along y and x -> last block row/column is 1 voxel wide,
    # same layout as a 2305 image processed with 256 blocks
    blocksize = (8, 8, 8)
    labels = np.zeros((12, 17, 17), dtype=np.uint32)
    labels[1:11, 3:17, 3:17] = 1  # one object crossing all block boundaries
    block_indices, faces, all_ids = _split_into_blocks(labels, blocksize)

    new_labeling = _determine_merge_relabeling(
        block_indices, faces, all_ids, label_dist_th=1.0
    )

    merged = np.unique(_apply_new_labeling(new_labeling, all_ids))
    # all interior pieces of the object get merged into one label
    assert 0 not in merged
    assert len(merged) < len(all_ids)


def _dense_relabeling_reference(block_indices, faces, labels, label_dist_th=1.0):
    """Original dense implementation (graph over [0..max_label]) used as a reference."""
    import scipy.sparse
    from segmentation.distributed_cellpose import (
        _adjacent_faces, _shrink_labels, _across_block_label_grouping)
    import scipy.ndimage
    face_pairs = _adjacent_faces(block_indices, faces)
    used = labels.astype(int)
    label_range = int(used.max() + 1)
    structure = scipy.ndimage.generate_binary_structure(3, 1)
    maps = [np.empty((2, 0), dtype=np.uint32)]
    for ax, face in face_pairs:
        sl0 = tuple(slice(0, 1) if i == ax else slice(None) for i in range(face.ndim))
        sl1 = tuple(slice(1, 2) if i == ax else slice(None) for i in range(face.ndim))
        f = np.concatenate((_shrink_labels(face[sl0], ax, label_dist_th),
                            _shrink_labels(face[sl1], ax, label_dist_th)), axis=ax)
        maps.append(_across_block_label_grouping(f, structure))
    i, j = np.concatenate(maps, axis=1)
    g = scipy.sparse.coo_matrix((np.ones_like(i), (i, j)), shape=(label_range, label_range)).tocsr()
    nl = scipy.sparse.csgraph.connected_components(g, directed=False)[1]
    unused = np.ones(label_range, dtype=bool)
    unused[used] = 0
    nl[unused] = 0
    u, inv = np.unique(nl, return_inverse=True)
    return np.arange(len(u))[inv]


def _random_labels(shape, seed):
    import scipy.ndimage
    rng = np.random.default_rng(seed)
    seeds = np.zeros(shape, dtype=np.uint32)
    pts = rng.integers(0, np.array(shape), size=(40, 3))
    seeds[tuple(pts.T)] = np.arange(1, 41)
    labels = scipy.ndimage.grey_dilation(seeds, size=(5, 5, 5))
    labels[rng.random(shape) < 0.05] = 0
    return labels


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compact_relabeling_matches_dense_reference(seed):
    labels = _random_labels((20, 24, 24), seed)
    block_indices, faces, all_ids = _split_into_blocks(labels, (8, 8, 8))

    new_labeling = _determine_merge_relabeling(block_indices, faces, all_ids, label_dist_th=1.0)
    dense = _dense_relabeling_reference(block_indices, faces, all_ids, label_dist_th=1.0)

    compact_result = _apply_new_labeling(new_labeling, all_ids)
    dense_result = dense[all_ids]
    # same partition of the labels (component numbering may differ)
    assert len(np.unique(compact_result)) == len(np.unique(dense_result))
    pairs = np.unique(np.stack((compact_result, dense_result)), axis=1)
    assert pairs.shape[1] == len(np.unique(dense_result))
    assert 0 not in compact_result


def test_relabeling_with_large_sparse_ids_uses_little_memory():
    # ids like the real block encoded ids (block index * 100000 + local id), ~1.1e9
    labels = np.zeros((12, 17, 17), dtype=np.uint32)
    labels[1:11, 3:17, 3:17] = 1
    block_indices, faces, all_ids = _split_into_blocks(labels, (8, 8, 8), id_multiplier=100_000_000)
    assert all_ids.max() > 500_000_000

    new_labeling = _determine_merge_relabeling(block_indices, faces, all_ids, label_dist_th=1.0)

    assert new_labeling.shape == (2, len(all_ids) + 1)  # one entry per used label + background
    block = np.array([[[0, all_ids[0]], [all_ids[-1], 12345]]], dtype=np.uint32)
    relabeled = _apply_new_labeling(new_labeling, block)
    assert relabeled[0, 0, 0] == 0  # background
    assert relabeled[0, 1, 1] == 0  # unknown id
    assert relabeled[0, 0, 1] > 0 and relabeled[0, 1, 0] > 0


def test_merge_all_boxes_groups_by_id():
    boxes = [
        (slice(0, 2), slice(0, 2), slice(0, 2)),
        (slice(5, 6), slice(5, 6), slice(5, 6)),
        (slice(1, 4), slice(1, 3), slice(0, 1)),
    ]
    merged = _merge_all_boxes(boxes, np.array([2, 1, 2]))
    assert merged == [
        (slice(5, 6), slice(5, 6), slice(5, 6)),
        (slice(0, 4), slice(0, 3), slice(0, 2)),
    ]
