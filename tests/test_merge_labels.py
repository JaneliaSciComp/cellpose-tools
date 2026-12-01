import numpy as np
import pytest

from segmentation.distributed_cellpose import (
    _block_faces,
    _determine_merge_relabeling,
    _shrink_labels,
)


def _split_into_blocks(labels, blocksize):
    """Split a labels volume into blocks, giving each block globally unique ids."""
    nblocks = [int(np.ceil(s / b)) for s, b in zip(labels.shape, blocksize)]
    block_indices, faces, all_ids = [], [], []
    for block_index in np.ndindex(*nblocks):
        sl = tuple(
            slice(i * b, min((i + 1) * b, s))
            for i, b, s in zip(block_index, blocksize, labels.shape)
        )
        block = labels[sl].astype(np.uint32)
        offset = (np.ravel_multi_index(block_index, nblocks) + 1) * 1000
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

    merged = np.unique(new_labeling[all_ids])
    # all interior pieces of the object get merged into one label
    assert 0 not in merged
    assert len(merged) < len(all_ids)
