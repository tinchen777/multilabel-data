# -*- coding: utf-8 -*-
# Python version: 3.9
# @TianZhen

from __future__ import annotations
from torchvision.datasets.folder import default_loader
# from torch.utils.data import (Dataset, Subset, ConcatDataset)
import numpy as np
from numpy.typing import NDArray
from cobra_log import trace_exc
from typing import (Any, Union, Optional, Callable, Iterable, TYPE_CHECKING)

from . import wenger as wg

if TYPE_CHECKING:
    from .builder import DatasetBuilder
    from .core import DataSet, SubDataSet, ConcatDataSet


T_D = Union["DataSet", "SubDataSet", "ConcatDataSet", "Dataset", "Subset", "DatasetBuilder"]


def img_loader(path_sample: NDArray[Any]) -> tuple[NDArray[Any], ...]:
    r"""
    Load image data and label from path sample.

    Parameters
    ----------
        path_sample : NDArray[Any]
            A sample of a form `(image_data_path, label1, label2, ...)`.

    Returns
    -------
        tuple[NDArray[Any], ...]
            Loaded image data and labels.
    """
    return np.array(default_loader(path_sample[0])), *path_sample[1:]


def set_default_class_to_idx(targets: NDArray[np.int16], empty_label: int):
    r"""
    Set default class to index mapping for targets.

    Parameters
    ----------
        targets : NDArray[np.int16]
            The targets of a dataset.

        empty_label : int
            The label for empty targets, add `None` class at the end of the mapping if `empty_label` is in `targets`.

    Returns
    -------
        dict[Any, int]
            A dictionary mapping class names to indices.
    """
    # get unique targets
    unique_targets = np.unique(targets)
    # set non-empty label class_to_idx
    result: dict[Any, int] = {int(unique_target): int(unique_target) for unique_target in unique_targets if unique_target != empty_label}
    # add empty label if exists
    if empty_label in unique_targets:
        result[None] = empty_label

    return result


def get_from_array(arr: NDArray[Any], index: Union[int, slice, Iterable[int]], transf: Optional[Callable[..., Any]] = None, dtype: Optional[Any] = None, threshold: int = 500):
    r"""
    Get samples from an array by index or slice, with optional transformation.

    Parameters
    ----------
        arr : NDArray[Any]
            A numpy array containing the samples.

        index : Union[int, slice, Iterable[int]]
            Index or indices of the samples.
            - _int_: Get a single sample at the specified index.
            - _slice_: Get samples by slice.
            - _Iterable[int]_: Get samples by indices.

        transf : Optional[Callable[..., Any]], default to `None`
            A function to transform the samples.

        dtype : Optional[Any], default to `None`
            The desired data type of the output array.

        threshold : int, default to `500`
            Threshold for parallel processing.

    Returns
    -------
        int
            Single sample at the index, transformed to `int`.
        NDArray[np.int16]
            Samples at the indices.

    Raises
    ------
        ValueError
    """
    if isinstance(index, int):
        # get single sample
        try:
            sample = arr[index]
            result = sample if transf is None else transf(sample)
        except Exception as e:
            raise ValueError(trace_exc(f"Get Single At [{index}] Error", e))
    else:
        try:
            if isinstance(index, slice):
                # get samples by slice
                samples = arr[index]
            else:
                # get samples by indices
                index_arr = wg.to_array(index, copy=False, dtype=np.int64)
                samples = np.take(arr, index_arr, axis=0)
            # apply transform
            if transf is None:
                result = samples
            else:
                if len(samples) > threshold:
                    # parallel processing
                    samples_list = wg.parallel_map(transf, samples, axis=1)
                else:
                    # normal processing
                    samples_list = [transf(sample) for sample in samples]
                result = np.array(samples_list, copy=False)
        except Exception as e:
            raise ValueError(trace_exc(f"Get Multiple At [{index}] Error", e))
    # convert to dtype
    if dtype is not None:
        result = result.astype(dtype, copy=False)

    return result
