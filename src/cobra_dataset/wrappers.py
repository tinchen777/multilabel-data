# -*- coding: utf-8 -*-
# Python version: 3.9
# @TianZhen

from torchvision.datasets.folder import default_loader
from torch.utils.data import (Dataset, Subset, ConcatDataset)
import pandas as pd
import numpy as np
from numpy.typing import NDArray
from cobra_log import (info, warning, error, trace_exc)
from typing import (Any, Union, Optional, Literal, Callable, Iterable, overload)

from . import myath as mth
from . import wenger as wg


class WrapperDataSet(DataSet):
    r"""
    Base class of dataset wrapper, including `ConcatDataSet` and `SubDataSet`.
    """
    _original_indices: pd.DataFrame

    DATASETS_DICT: dict[int, DataSet] = {}  # dict of datasets, key is the dataset ID

    def __init__(self, name: str):
        r"""
        Initialize of `WrapperDataSet`.

        Parameters
        ----------
            name : str
                Name of the dataset wrapper.
        """
        # dataset
        self.dataset = self
        # name
        self.name = str(name)
        # data transform
        self.data_transf = None
        # as_root
        self.as_root = True

        # source, find the instance of non-wrapped dataset class
        self.source = self.dataset

        self.ID = id(self)
        self.CONTENT_ID = id(self.dataset)
        self.SOURCE_ID = id(self.source)

        self._multi_levels = {}

    def init(self):
        r"""
        Initialize the `data`, `multi_targets` and `multi_levels` attributes of the dataset wrapper based on the `original_indices`.

        Returns
        -------
            WrapperDataSet
                The initialized dataset wrapper.

        Raises
        ------
            ValueError
        """
        sort_indices_list: list[NDArray[np.int64]] = []
        data_list: list[NDArray[Any]] = []
        multi_targets_list: list[pd.DataFrame] = []
        levels_targets_transf: dict[str, Any] = {}
        levels_src_class_to_idx: dict[str, Optional[dict[Any, int]]] = {}
        try:
            assert len(self.original_indices) > 0, "Original Indices Is Empty"

            for ds_id in self.original_indices.columns:
                # for each original dataset

                assert ds_id in self.DATASETS_DICT, f"[{self.sign}] Original Dataset ID [{ds_id}] Not Found In Datasets Dict"
                # dataset
                dataset = self.DATASETS_DICT[ds_id]
                # indices
                indices = self.original_indices[ds_id].dropna()
                ds_indices = indices.to_numpy(copy=False, dtype=np.int64)
                # update sort indices
                sort_indices_list.append(indices.index.to_numpy(copy=False, dtype=np.int64))
                # update data
                data_list.append(dataset.data[ds_indices])
                # update multi-targets
                multi_targets_list.append(dataset.multi_targets.iloc[ds_indices])
                # update levels targets transf & src_class_to_idx
                for level_name, level in dataset.multi_levels.items():
                    # for each level of dataset

                    # update levels_targets_transf
                    if level_name in levels_targets_transf and levels_targets_transf[level_name] != level.transf:
                        warning(f"[{self.sign}] Level [{level_name}] Transf Already Exists, Will Be Updated", stack_level=2)
                    levels_targets_transf[level_name] = level.transf
                    # update levels_src_class_to_idx
                    try:
                        src_class_to_idx = level.src_class_to_idx
                    except Exception:
                        src_class_to_idx = None
                    if level_name not in levels_src_class_to_idx:
                        levels_src_class_to_idx[level_name] = src_class_to_idx
                    elif src_class_to_idx is not None:
                        level_src_class_to_idx = levels_src_class_to_idx[level_name]
                        if level_src_class_to_idx is not None:
                            # merge src_class_to_idx
                            level_src_class_to_idx.update(src_class_to_idx)
                        else:
                            # set src_class_to_idx
                            levels_src_class_to_idx[level_name] = src_class_to_idx

            # sort indices
            sort_indices = np.concatenate(sort_indices_list).argsort()
            # data
            self._data = np.concatenate(data_list)[sort_indices]
            # multi-targets
            self._multi_targets = pd.concat(multi_targets_list, copy=False).iloc[sort_indices]
            self._multi_targets.fillna(self.EMPTY_LABEL, inplace=True)
            self._multi_targets.reset_index(drop=True, inplace=True)
            self._multi_targets = self._multi_targets.astype(np.int16, copy=False)
            # multi-levels
            self._multi_levels = {}
            for level_name, level_transf in levels_targets_transf.items():
                # for each level
                self.add_target_level(
                    level=level_name,
                    targets="from_exists",
                    src_class_to_idx=levels_src_class_to_idx.get(level_name, None),
                    transf=level_transf
                )

            return self

        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Initialize With Original Indices Error", e))

    def trace_origin(self, dataset: T_D, index: Union[int, slice, Iterable[int], None] = None) -> pd.DataFrame:
        r"""
        Tracing the origin datasets and register them to `DATASETS_DICT`. Origin as type `DataSet`.

        Parameters
        ----------
            dataset : T_D
                An obj of dataset to be traced.

            index : Union[int, slice, Iterable[int], None], default to `None`
                Indices in the dataset selected for tracing.
                - _int_: Select single sample at the index.
                - _slice_: Select samples by slice.
                - _Iterable[int]_: Select samples by indices.
                - `None`: Select all dataset.

        Returns
        -------
            pd.DataFrame
                Original indices of the dataset, shape as [num_samples, num_original_datasets].

        Raises
        ------
            ValueError
        """
        try:
            if isinstance(dataset, (ConcatDataSet, ConcatDataset, Subset, SubDataSet)):
                # for concatenate dataset (ConcatDataSet) OR subdataset (Subset, SubDataSet)
                if isinstance(dataset, Subset):
                    # for subdataset (Subset)
                    dataset = SubDataSet(dataset.dataset, dataset.indices)
                elif isinstance(dataset, ConcatDataset):
                    # for concatenate dataset (ConcatDataset)
                    dataset = ConcatDataSet(*dataset.datasets)
                # original_indices
                original_indices = dataset.original_indices

            else:
                # for other dataset (DataSet, etc.)
                dataset = dataset if isinstance(dataset, DataSet) else DataSet(dataset)
                # register dataset to DATASETS_DICT
                # FIXME
                WrapperDataSet.DATASETS_DICT[dataset.ID] = dataset
                # original_indices
                original_indices = dataset.multi_targets.index.to_frame(index=False, name=dataset.ID)

            # checking
            if len(original_indices) > 0:
                # original_indices is not empty
                if index is not None:
                    indices_arr = get_from_array(
                        arr=np.arange(len(original_indices), dtype=np.int64),
                        index=index
                    )
                    original_indices = original_indices.iloc[indices_arr].dropna(axis=1, how="all")
                    original_indices.reset_index(drop=True, inplace=True)
                    if len(original_indices) == 0:
                        # after indexing, original_indices is empty
                        warning(f"[{self.sign}] Original Indices Tracked Is Empty After Indexing [{index}]", stack_level=2)
            else:
                # original_indices is empty
                warning(f"[{self.sign}] Original Indices Tracked Is Empty", stack_level=2)

            return original_indices

        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Trace Origin Datasets Error", e))

    @property
    def original_indices(self):
        r"""
        Original indices of the dataset wrapper, shape as [num_samples, num_original_datasets]. Raise `AttributeError` if not initialized.
        """
        try:
            return self._original_indices
        except Exception:
            raise AttributeError(f"[{self.sign}] Has No Attribute [original_indices], Do [init()] Before")


class ConcatDataSet(WrapperDataSet):
    r"""
    Wrapper class of Concatdataset.
    """
    def __init__(self, *datasets: T_D, name: Optional[str] = None):
        r"""
        Initialize of `ConcatDataSet`.

        Parameters
        ----------
            *datasets : T_D
                Objs of datasets to be concatenated.

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.
        """
        assert len(datasets) > 0, f"[{self.sign}] Requires At Least One Dataset"
        # name
        if name is None:
            try:
                first_name = datasets[0].name  # type: ignore
            except Exception:
                first_name = datasets[0].__class__.__name__
            name = f"Concat({first_name}{'...' if len(datasets) > 1 else ''})"

        super().__init__(name)
        # trace original datasets
        self._original_indices = pd.concat(
            [self.trace_origin(dataset) for dataset in datasets],
            ignore_index=True,
            copy=False
        )


class SubDataSet(WrapperDataSet):
    r"""
    Wrapper class of Subdataset.
    """
    def __init__(self, dataset: T_D, index: Union[int, slice, Iterable[int]], name: Optional[str] = None):
        r"""
        Initialize of `SubDataSet`.

        Parameters
        ----------
            dataset : T_D
                An obj of dataset.

            index : Union[int, slice, Iterable[int]]
                Index or indices of the samples.
                - _int_: Get single sample at the index.
                - _slice_: Get samples by slice.
                - _Iterable[int]_: Get samples by indices.

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.
        """
        # name
        if name is None:
            try:
                name = f"Sub({dataset.name})"  # type: ignore
            except Exception:
                name = f"Sub({dataset.__class__.__name__})"

        super().__init__(name)
        # trace original datasets
        self._original_indices = self.trace_origin(dataset, index=index)
