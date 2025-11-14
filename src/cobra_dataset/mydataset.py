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


T_D = Union[Dataset[Any], Subset[Any], ConcatDataset[Any], "DataSet", "SubDataSet", "ConcatDataSet", "DatasetBuilder"]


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


class DatasetBuilder(Dataset):
    r"""
    Class of dataset builder.
    """
    EMPTY_LABEL: int = -1
    THRESHOLD: int = 500  # threshold for parallel loading

    @classmethod
    def from_files(
        cls,
        path_with_labels: Iterable[tuple[Any, ...]],
        name: Optional[str] = None,
        loader: Callable[[Any], Any] = img_loader,
        main: Union[dict[Any, int], Iterable[Any], None] = None,
        **levels_class_desc: Union[dict[Any, int], Iterable[Any], None]
    ):
        r"""
        Initialize `DatasetBuilder` from files.

        Parameters
        ----------
            path_with_labels : list[tuple[Any, ...]]
                Samples of a form `(sample_path, label1, label2, ...)`.

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.

            loader : Callable[[str], Any], default to `img_loader`
                Load data from path samples.
                - `img_loader`: A function that takes in a path sample and returns a tuple of `(data, target1, target2, ...)`, the data is loaded by path string return as `np.ndarray`.

            main : Union[dict[Any, int], Iterable[Any], None], default to `None`
                The main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `main desc` will prioritize matching the first multi-targets (if any).

            **levels_class_desc : Union[dict[Any, int], Iterable[Any]], default to `{}`
                The non-main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `non-main desc` will match from the SECOND multi-target in order.

        Raises
        ------
            ValueError
        """
        try:
            # samples
            path_samples_arr = wg.to_array(path_with_labels, copy=False)
            assert len(path_samples_arr) > 0, "No Samples Provided"
            assert path_samples_arr.shape[1] > 0, "Samples Must Contain At Least Image Data Path"

            if len(path_samples_arr) > cls.THRESHOLD:
                # parallel loading
                samples = wg.parallel_map(func=loader, iterable=path_samples_arr, axis=1)
            else:
                # sequential loading
                samples = [loader(path_sample) for path_sample in path_samples_arr]

            return cls.from_samples(
                samples=samples,
                name=name,
                main=main,
                **levels_class_desc
            )
        except Exception as e:
            raise ValueError(trace_exc("[DatasetBuilder] Initialization From Files Error", e))

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[Any],
        name: Optional[str] = None,
        main: Union[dict[Any, int], Iterable[Any], None] = None,
        **levels_class_desc: Union[dict[Any, int], Iterable[Any], None]
    ):
        r"""
        Initialize `DatasetBuilder` from samples.

        Parameters
        ----------
            samples : Iterable[Any]
                Samples of the dataset. Each sample is as format `(data, target1, target2, ...)`.

                NOTE:  Data in samples try to `stack` as a `numpy.ndarray`, if not stackable, will be kept as `object`.

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.

            main : Union[dict[Any, int], Iterable[Any], None], default to `None`
                The main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `main desc` will prioritize matching the first multi-targets (if any).

            **levels_class_desc : Union[dict[Any, int], Iterable[Any]], default to `{}`
                The non-main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `non-main desc` will match from the SECOND multi-target in order.

        Raises
        ------
            ValueError
        """
        try:
            # samples_arr
            samples_arr = wg.to_array(samples, dtype=object, keep_arr_dtype=True)
            assert len(samples_arr) > 0, "No Samples Provided"
            # check dimension
            if samples_arr.ndim == 1:
                samples_arr = samples_arr.reshape(-1, 1)
            elif samples_arr.ndim != 2:
                raise ValueError(f"Samples Dimension[{samples_arr.ndim}] Error")
            # try to stack data
            data = samples_arr[:, 0]  # first column as data
            if data.dtype == object:
                try:
                    data = np.stack(data)  # type: ignore
                except Exception:
                    warning("[DatasetBuilder] Samples Data Not Stackable, Keep As Object", stack_level=2)

            return cls(
                data=data,
                multi_targets=samples_arr[:, 1:].astype(np.int16, copy=False) if samples_arr.shape[1] > 1 else None,  # rest columns as multi-targets
                name=name,
                main=main,
                **levels_class_desc
            )
        except Exception as e:
            raise ValueError(trace_exc("[DatasetBuilder] Initialization From Samples Error", e))

    def __init__(
        self,
        data: Iterable[Any],
        multi_targets: Optional[Iterable[Any]] = None,
        name: Optional[str] = None,
        main: Union[dict[Any, int], Iterable[Any], None] = None,
        **levels_class_desc: Union[dict[Any, int], Iterable[Any], None]
    ):
        r"""
        Initialize of `DatasetBuilder`.

        NOTE 1: `levels_class_desc` that does not match multi-targets will create empty targets (as `EMPTY_LABEL`) and append them to multi-targets.

        NOTE 2: Unmatched multi-targets will be REMOVED.

        Parameters
        ----------
            data : Iterable[Any]
                Data of the dataset.

            multi_targets : Optional[Iterable[Any]], default to `None`
                Multi-targets of the dataset.
                - _Iterable_: Multi-targets of the dataset, each item is targets for each level;
                - `None`: Set empty targets (as `EMPTY_LABEL`) for each level (include `main` level).

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.

            main : Union[dict[Any, int], Iterable[Any], None], default to `None`
                The main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `main desc` will prioritize matching the first multi-targets (if any).

            **levels_class_desc : Union[dict[Any, int], Iterable[Any]], default to `{}`
                The non-main class description of the dataset.
                - _dict_: A dict of the class name to the index for the dataset, i.e.: `class_to_idx`;
                - _list_: A list of the class name for the dataset, set index as the order of the class name.
                - `empty`: Set as default class_to_idx, i.e.: `{0: 0, 1: 1, ...}`.

                NOTE: `non-main desc` will match from the SECOND multi-target in order.
        """
        # name
        self.name = str(name) if name is not None else "DatasetBuilder"

        # data
        self.data = wg.to_array(data)

        # all_levels_class_desc (defined levels)
        all_levels_class_desc = {"main": main, **levels_class_desc}
        # multi_targets
        if multi_targets is not None:
            try:
                multi_targets_arr = wg.to_array(multi_targets)
                # check dimension
                if multi_targets_arr.ndim == 1:
                    multi_targets_arr = multi_targets_arr.reshape(-1, 1)
                elif multi_targets_arr.ndim != 2:
                    raise ValueError(f"Multi-Targets Dimension[{multi_targets_arr.ndim}] Error")
                # check multi_targets
                level_diff = multi_targets_arr.shape[1] - len(all_levels_class_desc)
                if level_diff > 0:
                    # too many levels in multi_targets_arr
                    warning(f"[{self.sign}] Last [{level_diff}] Level(s) In Multi-Targets Not Defined, Ignored", stack_level=2)
                    multi_targets_arr = multi_targets_arr[:, :-level_diff]
                elif level_diff < 0:
                    # add none targets
                    none_targets = np.full((len(multi_targets_arr), abs(level_diff)), self.EMPTY_LABEL)
                    multi_targets_arr = np.hstack((multi_targets_arr, none_targets))
            except Exception as e:
                error(f"[{self.sign}] Get Multi-Targets Error, Set As Empty", e)
                multi_targets_arr = np.full((len(self), len(all_levels_class_desc)), self.EMPTY_LABEL)
        else:
            multi_targets_arr = np.full((len(self), len(all_levels_class_desc)), self.EMPTY_LABEL)
        self._multi_targets = pd.DataFrame(multi_targets_arr, columns=list(all_levels_class_desc), dtype=np.int16, copy=False)
        # check length of multi_targets
        len_diff = len(self._multi_targets) - len(self)
        if len_diff > 0:
            # too many targets
            warning(f"[{self.sign}] Multi-Targets Length [{len(self._multi_targets)}] More Than To Data Length [{len(self)}], Remove Last [{len_diff}] Target(s)", stack_level=2)
            self._multi_targets = self._multi_targets[:-len_diff]
        elif len_diff < 0:
            # too few targets
            warning(f"[{self.sign}] Multi-Targets Length [{len(self._multi_targets)}] Less Than To Data Length [{len(self)}], Add Last [{abs(len_diff)}] Target(s)", stack_level=2)
            none_targets = pd.DataFrame(np.full((abs(len_diff), len(all_levels_class_desc)), self.EMPTY_LABEL), columns=self._multi_targets.columns, dtype=np.int16)
            self._multi_targets = pd.concat([self._multi_targets, none_targets], ignore_index=True)

        # levels class_to_idx
        self._levels_class_to_idx: dict[str, dict[Any, int]] = {}
        for level, class_desc in all_levels_class_desc.items():
            # for each level
            try:
                assert class_desc
                if isinstance(class_desc, list):
                    # class_desc as list
                    class_to_idx = {class_name: index for index, class_name in enumerate(class_desc)}
                elif isinstance(class_desc, dict):
                    # class_desc as dict
                    class_to_idx = {class_name: int(index) for class_name, index in class_desc.items()}
                else:
                    warning(f"[{self.sign}] Invalid Class Description Type[{type(class_desc)}] For Level [{level}], Set As Default")
                    raise TypeError
            except Exception:
                # as default
                class_to_idx = set_default_class_to_idx(targets=self(level), empty_label=self.EMPTY_LABEL)

            self._levels_class_to_idx[level] = class_to_idx

    def get_level_targets(self, level: Union[str, int] = "main") -> NDArray[np.int16]:
        r"""
        Get targets of the specified level.

        Parameters
        ----------
            level : Union[str, int], default to `main`
                Target level name or index.

        Returns
            NDArray[np.int16]
                Targets of the specified level.

        Raises
        ------
            ValueError
        """
        try:
            if isinstance(level, int):
                # as index
                return self._multi_targets.iloc[:, level].to_numpy()
            else:
                # as name
                return self._multi_targets[str(level)].to_numpy()
        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Get Level Targets [{level}] Error", e))

    @property
    def sign(self):
        r"""
        Sign of the dataset builder.
        """
        return f"{self.name}@{id(self)}"

    @property
    def level_names(self):
        r"""
        Level names of dataset.
        """
        return list(self._levels_class_to_idx)

    @property
    def multi_targets(self) -> pd.DataFrame:
        r"""
        Multi-targets of dataset. Shape as [num_samples, num_levels], dtype as `np.int16`.
        """
        return self._multi_targets

    def __call__(self, level: Union[str, int] = "main"):
        r"""
        Implement `get_level_targets()`.
        """
        return self.get_level_targets(level)

    def __getitem__(self, index: int) -> tuple[Any, list[int]]:
        try:
            return self.data[index], self._multi_targets.iloc[index].to_list()
        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Get Data At [{index}] Error, Must Less Than [{len(self)}]", e))

    def __len__(self):
        return len(self.data)


class DataSet(Dataset):
    r"""
    Wrapper class of dataset.

    NOTE 1: ALL level will be inherited if `multi-levels` and `multi-targets` are defined in the dataset.

    NOTE 2: The `multi-targets` levels are automatically sorted according to the order of `levels_targets_transf`. Specifically, main, defined level, inherited level (maintaining relative order). New levels are added at the end.

    Usage
    -----
    I. initialization
    >>> dataset = DataSet(cifar10, "cifar10", main=main_targets_transf)  # Initialize dataset

    II-I. add target level
    >>> dataset.add_target_level(level="new", targets=[1, 2, 3], transf=new_targets_transf)  # Add target level named "new", unmatched data is marked as `EMPTY_LABEL`.

    II-II. add target level with existing targets
    >>> dataset.multi_targets["test"] = dataset.multi_targets["main"] + 10
    >>> dataset.add_target_level(level="test", targets="from_exists")  # Add a new target level "test" based on existing "main" targets.

    III. output
    >>> main_targets_arr = dataset()[:]  # Get all main targets with main targets transform
    >>> data_arr = dataset.get_data(index=[0, 1, 2], with_transf=False)  # Get data by indices without data transform
    >>> data_arr, multi_targets_arr = dataset.get(index=[199::2])  # Get samples by indices with data transform
    >>> data, multi_targets_list = dataset[222]  # Get a sample by index

    IV. concatdataset
    >>> concatdataset = dataset1 + dataset2  # Concat two datasets, create a new ConcatDataSet

    V. subset
    >>> subset_dataset = dataset.subset(index=[1, 3, 5])  # Extract a subset of the dataset by indices
    """
    EMPTY_LABEL: int = -1
    THRESHOLD: int = 500  # threshold for parallel

    def __init__(
        self,
        dataset: T_D,
        name: Optional[str] = None,
        data_transf: Optional[Callable[..., Any]] = None,
        as_root: bool = False,
        main: Union[Callable[..., Any], None, Literal["no_change"]] = "no_change",
        **levels_targets_transf: Union[Callable[..., Any], None, Literal["no_change"]]
    ):
        r"""
        Initialize of `DataSet`.

        Parameters
        ----------
            dataset : T_D
                An obj of dataset.

            name : Optional[str], default to `None`
                Name of the dataset.
                - `None`: Set as default name.

            data_transf : Optional[Callable[..., Any]], default to `None`
                A function/transform that takes in an PIL image and returns a transformed version.

            as_root : bool, default to `False`
                Whether the dataset is used as the `root node` to limit the backtracking of `SubDataSet` or `ConcatDataSet`.

                NOTE: It does not affect `dataset.source`.

            main : Union[Callable[..., Any], None, Literal["no_change"]], default to `"no_change"`
                A function/transform that takes in main level of targets and returns a transformed version.
                - `None`: Set as NO TRANSFORM;
                - `"no_change"`: Keep the original (inherited) transform unchanged.

            **levels_targets_transf : Union[Callable[..., Any], None, Literal["no_change"]]
                A function/transform that takes in a level of targets and returns a transformed version.
                - `None`: Set as NO TRANSFORM;
                - `"no_change"`: Keep the original (inherited) transform unchanged.
        """
        # dataset
        self.dataset = dataset
        if isinstance(self.dataset, (ConcatDataSet, SubDataSet)) and not hasattr(self.dataset, "_data"):
            self.dataset.init()  # ensure dataset is initialized
        # name
        if name is None:
            try:
                self.name = f"DataSet({dataset.name})"  # type: ignore
            except Exception:
                self.name = f"DataSet({dataset.__class__.__name__})"
        else:
            self.name = str(name)
        # data transform
        self.data_transf = data_transf
        # as_root
        self.as_root = bool(as_root)

        # source, find the instance of non-wrapped dataset class
        self.source = self.dataset.source if isinstance(self.dataset, (DataSet, SubDataSet, ConcatDataSet)) else self.dataset

        self.ID = id(self)
        self.CONTENT_ID = id(self.dataset)
        self.SOURCE_ID = id(self.source)

        # original_samples_arr, shape as [(data1, target1, ...), ...]
        try:
            original_samples_arr = wg.to_array(self.dataset.samples, copy=False, dtype=object)  # type: ignore
        except Exception:
            original_samples_arr = None

        # all_levels_targets_transf (defined levels)
        try:
            # try to inherit non-main levels from dataset
            original_levels_targets_transf: dict[str, Any] = {str(level_name): "no_change" for level_name in self.dataset.level_names if level_name != "main"}  # type: ignore
        except Exception:
            original_levels_targets_transf = {}
        all_levels_targets_transf = {"main": main, **levels_targets_transf, **original_levels_targets_transf}

        ######
        # data
        ######
        # as type 1D NDArray[Any]
        try:
            try:
                # try data in dataset
                self._data = self.dataset.data  # type: ignore
            except Exception as e:
                # dataset.data not defined
                assert original_samples_arr is not None, trace_exc("Dataset Has No Attribute [samples]", e)
                assert original_samples_arr.ndim > 0, trace_exc("Invalid Dimension Of The Dataset Samples", e)
                # try data in original_samples_arr
                self._data = original_samples_arr[:, 0] if original_samples_arr.ndim > 1 else original_samples_arr
            if len(self._data) == 0:
                warning(f"[{self.sign}] No Data Get From [dataset.data] Or [dataset.samples]", stack_level=2)

        except Exception as e:
            error(f"[{self.sign}] Get Data For Dataset Error", e)
            self._data = np.array([])

        ###############
        # multi-targets
        ###############
        # as a df.DataFrame, shape as [num_samples, all_levels_targets_transf]
        # create multi_targets_df
        try:
            # dataset.multi_targets defined
            multi_targets_df = self.dataset.multi_targets  # type: ignore
            none_levels = list(set(all_levels_targets_transf).difference(multi_targets_df.columns))  # type: ignore
            if len(none_levels) > 0:
                # add none levels to multi_targets_df
                multi_targets_df[none_levels] = self.EMPTY_LABEL  # add none levels

            self._multi_targets = multi_targets_df.astype(np.int16)  # COPY

        except Exception as e1:
            # dataset.multi_targets not defined
            try:
                # try to create multi_targets array, shape as [multi_targets_len, levels]
                try:
                    # try multi_targets from dataset.targets
                    multi_targets = wg.to_array(self.dataset.targets, copy=False)  # type: ignore
                    # check dimension
                    if multi_targets.ndim == 1:
                        multi_targets = multi_targets.reshape(1, -1)
                    elif multi_targets.ndim != 2:
                        raise ValueError(f"Try To Create From [dataset.targets], Dimension[{multi_targets.ndim}] Error")
                    multi_targets = multi_targets.T
                    # warning(f"[{self.sign}] Multi-Targets Create From [dataset.targets]", e1, stack_level=2, dim=True)
                except AttributeError as e3:
                    # dataset.targets not defined
                    try:
                        # try multi_targets in original_samples_arr
                        assert original_samples_arr is not None, "Dataset Has No Attribute [samples]"
                        multi_targets = original_samples_arr[:, 1:]
                        # warning(f"[{self.sign}] Multi-Targets Create From [dataset.samples]", e3, e1, stack_level=2, dim=True)
                    except Exception as e4:
                        raise ValueError(trace_exc("Try To Create From [dataset.samples] Error", e4, e3, e1))

                # check multi_targets
                level_diff = multi_targets.shape[1] - len(all_levels_targets_transf)
                if level_diff > 0:
                    # too many levels in multi_targets
                    warning(f"[{self.sign}] Last [{level_diff}] Level(s) In Multi-Targets Not Defined, Ignored", stack_level=2)
                    multi_targets = multi_targets[:, :-level_diff]
                elif level_diff < 0:
                    # add none targets
                    none_targets = np.full((len(multi_targets), abs(level_diff)), self.EMPTY_LABEL)
                    multi_targets = np.hstack((multi_targets, none_targets))

            except Exception as e2:
                # create empty multi_targets
                warning(f"[{self.sign}] Set Multi-Targets As Empty[{len(all_levels_targets_transf)} Level(s)]", e2, e1, stack_level=2)
                multi_targets = np.full((len(self), len(all_levels_targets_transf)), self.EMPTY_LABEL)

            # create multi_targets_df
            self._multi_targets = pd.DataFrame(multi_targets, columns=list(all_levels_targets_transf), dtype=np.int16)
        # check length of multi_targets
        len_diff = len(self._multi_targets) - len(self)
        if len_diff > 0:
            # too many targets
            warning(f"[{self.sign}] Multi-Targets Length [{len(self._multi_targets)}] More Than To Data Length [{len(self)}], Remove Last [{len_diff}] Target(s)", stack_level=2)
            self._multi_targets = self._multi_targets[:-len_diff]
        elif len_diff < 0:
            # too few targets
            # warning(f"[{self.sign}] Multi-Targets Length [{len(self.__multi_targets)}] Less Than To Data Length [{len(self)}], Add Last [{abs(len_diff)}] Target(s)", stack_level=2)
            none_targets = pd.DataFrame(np.full((abs(len_diff), len(all_levels_targets_transf)), self.EMPTY_LABEL), columns=self._multi_targets.columns, dtype=np.int16)
            self._multi_targets = pd.concat([self._multi_targets, none_targets], ignore_index=True)
        # sort
        self._multi_targets = self._multi_targets[list(all_levels_targets_transf)]

        ##############
        # multi-levels
        ##############
        # try to inherit from dataset
        try:
            # dataset.multi_levels defined
            self._multi_levels: dict[str, TargetLevel] = dict(self.dataset.multi_levels)  # type: ignore  # COPY
        except Exception:
            # dataset.multi_levels not defined
            self._multi_levels = {}
        # update or add target levels
        for level, level_transf in all_levels_targets_transf.items():
            # for each level
            self.add_target_level(
                level=level,
                targets="from_exists",
                transf=level_transf
            )

    def get_src_class_to_idx(self, level: str = "main", verbose: bool = True) -> Optional[dict[Any, int]]:
        r"""
        Get source class to index of the dataset.

        NOTE: The search priority order is: 1. try as DataSet; 2. try as DataSet source; 3. try as Dataset source (main ONLY); 4. try as DatasetBuilder source; 5. try to create from level targets; 6. as None.

        Parameters
        ----------
            level : str, default to `main`
                Target level name.

            verbose : bool, default to `True`
                Whether to print warning messages when the source class to index is not found or an error occurs.

        Returns
        -------
            dict[Any, int]
                A dict of the class name to the index for the target level of SOURCE dataset.
                e.g. {"cat": 3}.

        Raises
        ------
            AssertionError
                If `level` is not a string.
        """
        assert level and isinstance(level, str), f"[{self.sign}] Level Name [{level}] Error For Get Source Class To Index"

        try:
            # 1. try as DataSet
            return self.dataset(level).src_class_to_idx  # type: ignore
        except Exception:

            level_targets = None
            try:
                # 2. try as DataSet source
                level_targets = self.source(level).targets  # type: ignore
                return self.source(level).class_to_idx  # type: ignore
            except Exception as e1:
                try:
                    # 3. try as Dataset source (main ONLY)
                    if level == "main":
                        level_targets = self.source.targets  # type: ignore
                        return self.source.class_to_idx  # type: ignore
                    else:
                        raise TypeError("Not Main Level For Dataset Source")
                except Exception as e2:
                    try:
                        # 4. try as DatasetBuilder source
                        return self.source._levels_class_to_idx[level]  # type: ignore
                    except Exception as e3:
                        try:
                            # 5. as default
                            assert level_targets is not None, "Level Targets Not Found From Source Dataset"
                            if verbose:
                                warning(f"[{self.sign}] Get Source Class To Index For Level [{level}] Error, Set As Default", e3, e2, e1, stack_level=2, dim=True)

                            return set_default_class_to_idx(targets=level_targets, empty_label=self.EMPTY_LABEL)
                        except Exception as e4:
                            # 6. as None
                            if verbose:
                                error(f"[{self.sign}] Get Source Class To Index For Level [{level}] Error, Set As [None]", e4, e3, e2, e1, stack_level=2)

                            return None

    def add_target_level(
        self,
        level: str,
        targets: Union[Iterable[Any], Any, Literal["from_exists"]] = None,
        src_class_to_idx: Union[dict[Any, int], str, Literal["from_exists"], None] = "from_exists",
        class_to_idx: Optional[dict[Any, int]] = None,
        transf: Union[Callable[..., Any], None, Literal["no_change"]] = "no_change",
    ):
        r"""
        Add a target level to the dataset.

        NOTE: Always update the `multi-levels`.

        Parameters
        ----------
            level : str
                Target level name.

            targets : Union[Iterable[Any], Any, Literal["from_exists"]], default to `from_exists`
                The targets of level.
                - _Iterable_: A list of targets for the level, update the `multi-targets` of the dataset.
                - _Any_: A single target for all data, convert to _int_, update the `multi-targets` of the dataset.
                - `None`: A non-target for all data, set as `EMPTY_LABEL`, update the `multi-targets` of the dataset.
                - `from_exists`: Copy from the existing target level, must already exist in the `multi-targets` of the dataset.

            src_class_to_idx : Union[dict[Any, int], str, Literal["from_exists"]], default to `from_exists`
                A dict of the class name to the index for the level of source dataset.
                - _str_: Copied from `src_class_to_idx` of the specified level (must already exist in the source dataset), same as `dataset.get_src_class_to_idx(src_class_to_idx)`.
                - `from_exists`: Copied from the existing target level, must already exist in the source dataset, same as `dataset.get_src_class_to_idx(level)`.

            class_to_idx : Optional[dict[Any, int]], default to `None`
                OPTIONAL. A dict of the class name to the index for the level.
                - `NOT exists`: Based on the current `src_class_to_idx` of the level.

            transf : Union[Callable[..., Any], None, Literal["no_change"]], default to `no_change`
                A function/transform that takes in a level of targets and returns a transformed version.
                - _Callable_: A function that takes in a level of targets and returns a transformed version.
                - `None`: Set as NO TRANSFORM.
                - `no_change`: Keep the original transform if exist in `multi-levels`, otherwise set as NO TRANSFORM.

        Returns
        -------
            TargetLevel
                A target level of dataset.

        Raises
        ------
            ValueError
        """
        try:
            # src_class_to_idx
            if isinstance(src_class_to_idx, str):
                # as level str
                new_src_class_to_idx = self.get_src_class_to_idx(
                    level if src_class_to_idx == "from_exists" else src_class_to_idx,
                    verbose=False
                )
            else:
                # as dict
                if isinstance(src_class_to_idx, dict):
                    new_src_class_to_idx = src_class_to_idx
                else:
                    if src_class_to_idx is not None:
                        error(f"[{self.sign}] Get Source Class To Index For Level [{level}] Error, Type [{type(src_class_to_idx)}] Error, Set As [None]", stack_level=2)
                    new_src_class_to_idx = None

            # class_to_idx
            if class_to_idx is None:
                try:
                    # try to inherit from dataset
                    class_to_idx = self.dataset(level).class_to_idx  # type: ignore
                except Exception:
                    pass

            # targets
            if targets == "from_exists":
                # from multi-targets
                assert level in self._multi_targets.columns, f"Target Level [{level}] Not Exists In Multi-Targets With Targets ['from_exists']"
            else:
                # as new
                # update multi-targets
                if level in self._multi_targets.columns:
                    warning(f"[{self.sign}] Target Level [{level}] Already Exists In Multi-Targets, Will Be Updated", stack_level=2, dim=True)
                if targets is None:
                    # as non-targets
                    targets = self.EMPTY_LABEL
                targets_val = targets
                if np.isscalar(targets_val):
                    # as single value
                    targets_val = np.full(len(self), targets_val, dtype=np.int16)
                else:
                    # as iterable
                    targets_val = wg.to_array(targets_val, copy=False, dtype=np.int16)
                    if len(targets_val) != len(self):
                        targets_val = pd.Series(targets_val).reindex(self._multi_targets.index, fill_value=self.EMPTY_LABEL)
                self._multi_targets[level] = targets_val

            if level in self._multi_levels and targets != "from_exists":
                warning(f"[{self.sign}] Target Level [{level}] Already Exists In Multi-Levels, Will Be Updated", stack_level=2, dim=True)

            # transf
            if transf == "no_change":
                if level in self._multi_levels:
                    new_transf = self._multi_levels[level].transf
                else:
                    new_transf = None
            else:
                new_transf = transf

            # update multi-levels
            target_level = TargetLevel(
                df=self._multi_targets,
                level=level,
                src_class_to_idx=new_src_class_to_idx,
                class_to_idx=class_to_idx,
                transf=new_transf,
                empty_label=self.EMPTY_LABEL
            )
            self._multi_levels[level] = target_level

            return target_level

        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Add Target Level [{level}] Error", e))

    def del_target_level(self, level: str):
        r"""
        Delete a target level from the dataset.

        Parameters
        ----------
            level : str
                Target level name.
        """
        level = str(level)
        try:
            assert level != "main", "Target Level [main] Can Not Be Deleted"
            assert level in self._multi_levels, f"Target Level [{level}] Not Exists In Multi-Levels"
            # del from multi-levels
            del self._multi_levels[level]
            # del from multi-targets
            if level in self._multi_targets.columns:
                self._multi_targets.drop(columns=[level], inplace=True)

        except Exception as e:
            warning(f"[{self.sign}] Delete Target Level [{level}] Error", e, stack_level=2, dim=True)
        else:
            info(f"[{self.sign}] Delete Target Level [{level}] Success", stack_level=2)

    def subset(self, index: Union[int, slice, Iterable[int]]):
        r"""
        Extract a `SubDataSet` of dataset by indices.

        Parameters
        ----------
            index : Union[int, slice, Iterable[int]]
                Index or indices of the samples.
                - _int_: Get single sample at the index.
                - _slice_: Get samples by slice.
                - _Iterable[int]_: Get samples by indices.

        Returns
        -------
            SubDataSet
                A subset of dataset.

        Raises
        ------
            ValueError
        """
        try:
            return SubDataSet(self, index)
        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Extract Subset By Indices [{index}] Error", e))

    @overload
    def get_data(self, index: int, with_transf: bool = True) -> Any: ...
    @overload
    def get_data(self, index: Union[slice, Iterable[int]], with_transf: bool = True) -> NDArray[Any]: ...

    def get_data(self, index: Union[int, slice, Iterable[int]], with_transf: bool = True):
        r"""
        Get data at the specified index or indices.

        NOTE: Parallel processing is used when the number of indices is greater than or equal to `PARALLEL_THRESHOLD`.

        Parameters
        ----------
            index : Union[int, slice, Iterable[int]]
                Index or indices of the data.
                - _int_: Get single data at the index.
                - _slice_: Get data by slice.
                - _Iterable[int]_: Get data by indices.

            with_transf : bool, default to `True`
                Whether to transform the data based on `transf`.

        Returns
        -------
            Any
                Single data at the index.
            NDArray[Any]
                data at the indices.

        Raises
        ------
            ValueError
        """
        try:
            return get_from_array(
                arr=self.data,
                index=index,
                transf=self.data_transf if with_transf else None,
                threshold=self.THRESHOLD
            )
        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Get Data Error", e))

    @overload
    def get(self, index: int, with_transf: bool = True) -> tuple[Any, list[int]]: ...
    @overload
    def get(self, index: Union[slice, Iterable[int]], with_transf: bool = True) -> tuple[NDArray[Any], NDArray[np.int16]]: ...

    def get(self, index: Union[int, slice, Iterable[int]], with_transf: bool = True) -> Union[tuple[Any, list[int]], tuple[NDArray[Any], NDArray[np.int16]]]:
        r"""
        Get samples at the specified index or indices.

        NOTE: Parallel processing is used when the number of indices is greater than or equal to `PARALLEL_THRESHOLD`.

        Parameters
        ----------
            index : Union[int, slice, Iterable[int]]
                Index or indices of the samples.
                - _int_: Get single sample at the index.
                - _slice_: Get samples by slice.
                - _Iterable[int]_: Get samples by indices.

            with_transf : bool, default to `True`
                Whether to transform the samples based on `transf`.

        Returns
        -------
            tuple[Any, list[int]]
                Single sample at the index.
            tuple[NDArray[Any], NDArray[np.int16]]
                samples at the indices.

        Raises
        ------
            ValueError
        """
        try:
            # get multi-targets, shape as [num_samples, num_levels]
            multi_targets = np.stack([target_level.get(index, with_transf) for target_level in self._multi_levels.values()]).T

            if isinstance(index, int):
                # single index
                return self.get_data(index, with_transf), multi_targets.tolist()
            else:
                # multiple indices
                return self.get_data(index, with_transf), multi_targets

        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Get Samples By Indices [{index}] Error", e))

    @property
    def sign(self):
        r"""
        Sign of the dataset.
        """
        return f"{self.name}@{self.ID}"

    @property
    def is_root(self):
        r"""
        Whether the dataset is the root node. `as_root` is `True` or `dataset` is same as `source`.
        """
        return (self.CONTENT_ID == self.SOURCE_ID) or self.as_root

    @property
    def is_multi_targets(self):
        r"""
        Whether the dataset is multi-targets.
        """
        return len(self._multi_levels) > 1

    @property
    def level_names(self):
        r"""
        Level names of dataset.
        """
        return list(self._multi_levels)

    @property
    def data(self) -> NDArray[Any]:
        r"""
        Data of dataset. Shape as [num_samples, ...], dtype as `np.object`. Raise `AttributeError` if not defined.
        """
        try:
            return self._data
        except Exception:
            raise AttributeError(f"[{self.sign}] Has No Attribute [data]")

    @property
    def multi_targets(self) -> pd.DataFrame:
        r"""
        Multi-targets of dataset. Shape as [num_samples, num_levels], dtype as `np.int16`. Raise `AttributeError` if not defined.
        """
        try:
            return self._multi_targets
        except Exception:
            raise AttributeError(f"[{self.sign}] Has No Attribute [multi_targets]")

    @property
    def multi_levels(self):
        r"""
        Multi-levels of dataset. A dict of `TargetLevel` objects, key as level name.
        """
        return self._multi_levels

    def __call__(self, level: str = "main"):
        try:
            return self._multi_levels[level]
        except Exception:
            raise ValueError(f"[{self.sign}] Get Target Level [{level}] Error")

    def __add__(self, other: T_D):  # type: ignore
        return ConcatDataSet(self, other)

    @overload
    def __getitem__(self, index: int) -> tuple[Any, list[int]]: ...
    @overload
    def __getitem__(self, index: Union[slice, Iterable[int]]) -> tuple[NDArray[Any], NDArray[np.int16]]: ...

    def __getitem__(self, index: Union[int, slice, Iterable[int]]):
        return self.get(index, with_transf=True)

    def __len__(self):
        return len(self.data)


class TargetLevel(object):
    r"""
    Class of target level for dataset.

    NOTE: For multi-targets of dataset.
    """
    THRESHOLD: int = 500  # threshold for parallel

    def __init__(
        self,
        df: pd.DataFrame,
        level: str = "main",
        src_class_to_idx: Optional[dict[Any, int]] = None,
        class_to_idx: Optional[dict[Any, int]] = None,
        transf: Optional[Callable[..., Any]] = None,
        empty_label: int = -1
    ):
        r"""
        Initialize of `TargetLevel`.

        Parameters
        ----------
            df : pd.DataFrame
                DataFrame of multi-targets, shape as [num_samples, num_levels], dtype as `np.int16`.

                NOTE: Usually used as a reference to the original df, data changes need to be kept SYNCHRONIZED.

            level : str, default to `main`
                Target level name of the level.

            src_class_to_idx : Optional[dict[Any, int]], default to `None`
                OPTIONAL. A dict of the class name to the index for the level of source dataset.

            class_to_idx : Optional[dict[Any, int]], default to `None`
                OPTIONAL. A dict of the class name to the index for the level.
                - `NOT exists`: Based on the current `src_class_to_idx`.

            transf : Optional[Callable[..., Any]], default to `None`
                OPTIONAL. A function/transform that takes in a level of targets and returns a transformed version.

            empty_label : int, default to `-1`
                The label for non-targets, default to `-1`.
        """
        self.__target_counts = None
        self.__class_to_idx = None
        self.__transf = None

        self.EMPTY_LABEL = empty_label
        self.__df = df
        self.__level = str(level)
        # check level dtype
        assert self.targets_df.dtype == np.int16, f"[{self.sign}] Dtype [{self.targets_df.dtype}] In DataFrame Error, Must Be [np.int16]"

        self.set_transf(transf)
        self.reset(src_class_to_idx, class_to_idx)

    def reset(self, src_class_to_idx: Optional[dict[Any, int]] = None, class_to_idx: Optional[dict[Any, int]] = None):
        r"""
        Reset attrubutes (`target_counts`, `src_class_to_idx`, `class_to_idx`) of target level based on the current `multi-targets` and `src_class_to_idx`.

        NOTE: This method should be called after the change of `multi-targets`, `src_class_to_idx` for this level.

        Parameters
        ----------
            src_class_to_idx : Optional[dict[Any, int]], default to `None`
                OPTIONAL. A dict of the class name to the index for the level of source dataset.

            class_to_idx : Optional[dict[Any, int]], default to `None`
                OPTIONAL. A dict of the class name to the index for the level.
                - `NOT exists`: Based on the current `src_class_to_idx`.

        Raises
        ------
            ValueError
        """
        # src_class_to_idx
        self.__src_class_to_idx = src_class_to_idx
        # target_counts
        try:
            self.__target_counts = self.targets_df.value_counts().sort_index().to_dict()
        except Exception as e:
            error(f"[{self.sign}] Reset Target Counts Error, Set As [None]", e)
            self.__target_counts = None
        # class_to_idx
        based_class_to_idx = class_to_idx if isinstance(class_to_idx, dict) and class_to_idx else self.__src_class_to_idx
        try:
            try:
                # try based_class_to_idx
                assert based_class_to_idx is not None, "No Based Class To Index"
                self.__class_to_idx = {label: index for label, index in based_class_to_idx.items() if index in self.target_counts}
            except Exception as e:
                # as default
                self.__class_to_idx = set_default_class_to_idx(targets=self.targets, empty_label=self.EMPTY_LABEL)
                warning(f"[{self.sign}] Reset Class To Index Error, Set As Default", e, dim=True, stack_level=2)
        except Exception as e:
            # as None
            error(f"[{self.sign}] Reset Class To Index Error, Set As [None]", e, stack_level=2)
            self.__class_to_idx = None

    def set_transf(self, transf: Optional[Callable[..., Any]]):
        r"""
        Set new transform function of the target level.

        Parameters
        ----------
            transf : Optional[Callable[..., Any]]
                A function/transform that takes in a level of targets and returns a transformed version.
        """
        if self.__transf is not None:
            warning(f"[{self.sign}] Transform Already Exists, Update As {'[None]' if transf is None else 'New'}")
        self.__transf = transf

    @overload
    def get(self, index: int, with_transf: bool = True) -> int: ...
    @overload
    def get(self, index: Union[slice, Iterable[int]], with_transf: bool = True) -> NDArray[np.int16]: ...

    def get(self, index: Union[int, slice, Iterable[int]], with_transf: bool = True) -> Union[int, NDArray[np.int16]]:
        r"""
        Get target(s) at the specified index or indices.

        NOTE: Parallel processing is used when the number of indices is greater than or equal to `PARALLEL_THRESHOLD`.

        Parameters
        ----------
            index : Union[int, slice, Iterable[int]]
                Index or indices of the target(s).
                - _int_: Get single target at the index.
                - _slice_: Get targets by slice.
                - _Iterable[int]_: Get targets by indices.

            with_transf : bool, default to `True`
                Whether to transform the targets based on `transf`.

        Returns
        -------
            int
                Single target at the index, transformed to `int`.
            NDArray[np.int16]
                Targets at the indices, transformed to `np.int16`.

        Raises
        ------
            ValueError
        """
        try:
            result = get_from_array(
                arr=self.targets,
                index=index,
                transf=self.transf if with_transf else None,
                dtype=np.int16,
                threshold=self.THRESHOLD
            )
            return result if isinstance(result, np.ndarray) else int(result)
        except Exception as e:
            raise ValueError(trace_exc(f"[{self.sign}] Get Target(s) Error", e))

    @property
    def sign(self):
        r"""
        Sign of the target level.
        """
        return f"Targets({self.__level})"

    @property
    def level(self):
        r"""
        Target level name.
        """
        return self.__level

    @property
    def targets_df(self):
        r"""
        Targets DataFrame (Series) of the target level. Raise `AttributeError` if not exists.
        """
        try:
            return self.__df[self.level]
        except Exception:
            raise AttributeError(f"[{self.sign}] Get Attribute [targets_df] Error")

    @property
    def targets(self) -> NDArray[np.int16]:
        r"""
        Targets (WITHOUT TRANSFORM) of the target level.
        """
        return self.targets_df.to_numpy()

    @property
    def target_counts(self) -> dict[int, int]:
        r"""
        Target count (WITHOUT TRANSFORM) of the target level, i.e.: {label: count, ...}. Raise `AttributeError` if not exists.
        """
        if self.__target_counts is not None:
            return self.__target_counts
        else:
            raise AttributeError(f"[{self.sign}] Get Attribute [target_counts] Error")

    @property
    def src_class_to_idx(self):
        r"""
        A dict of the class name to the index for the target level of SOURCE dataset. e.g. {"cat": 3}. Raise `AttributeError` if not exists.
        """
        if self.__src_class_to_idx is not None:
            return self.__src_class_to_idx
        else:
            raise AttributeError(f"[{self.sign}] Get Attribute [src_class_to_idx] Error")

    @property
    def class_to_idx(self):
        r"""
        A dict of the class name to the index (WITHOUT TRANSFORM) for the target level. e.g. {"cat": 3}. Raise `AttributeError` if not exists.
        """
        if self.__class_to_idx is not None:
            return self.__class_to_idx
        else:
            raise AttributeError(f"[{self.sign}] Get Attribute [class_to_idx] Error")

    @property
    def classes(self):
        r"""
        Class name for each class (WITHOUT TRANSFORM) of the target level. Raise `AttributeError` if not exists.
        """
        try:
            return list(self.class_to_idx)
        except Exception:
            raise AttributeError(f"[{self.sign}] Get Attribute [classes] Error")

    @property
    def class_indices(self) -> NDArray[np.int16]:
        r"""
        Class index for each class (WITHOUT TRANSFORM) of the target level. Raise `AttributeError` if not exists.
        """
        try:
            return np.array(list(self.class_to_idx.values()), dtype=np.int16)
        except Exception:
            raise AttributeError(f"[{self.sign}] Get Attribute [class_indices] Error")

    @property
    def transf(self):
        r"""
        Transform function of the target level.
        """
        return self.__transf

    @overload
    def __getitem__(self, index: Union[slice, Iterable[int]]) -> NDArray[np.int16]: ...
    @overload
    def __getitem__(self, index: int) -> int: ...

    def __getitem__(self, index: Union[int, slice, Iterable[int]]):
        return self.get(index, with_transf=True)

    def __len__(self):
        return len(self.targets_df)

    def __str__(self):
        # self.targets_df.info(verbose=True)
        return str(self.targets_df)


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


class DataSetIndexPartitioner(object):
    r"""
    Class of partition dataset indices to several sub-dataset indices.
    """
    def __init__(self, labels_array: NDArray[np.int16], classes: Optional[NDArray[np.int16]] = None, data_indices_array: Optional[NDArray[np.int64]] = None):
        r"""
        Initialize `DataSetIndexPartitioner`.

        Parameters
        ----------
            labels_array : NDArray[np.int16]
                The labels array of the dataset to be partitioned. Shape as `[N]`. Must be `non-negative`.

            classes : Optional[NDArray[np.int16]], default to `None`
                The class indices of the dataset to be partitioned.
                - `None`: Set as default classes, i.e.: `[0, 1, 2, ..., max_label_of_labels_array]`;

            data_indices_array : Optional[NDArray[np.int64]], default to `None`
                A new data indices array, corresponding to each data label (`labels_array`), replacing the default data index (consecutive positive integers starting from 0).

        Raises
        ------
            ValueError
        """
        try:
            # label_array. Shape as [N]
            assert isinstance(labels_array, np.ndarray) and (labels_array >= 0).all(), "Invalid Labels Array"
            self.__labels_array = labels_array.astype(np.int16)
            num_data = len(self.__labels_array)
            assert num_data, "No Data Label"
            max_label = int(self.__labels_array.max())
            # classes
            try:
                assert classes is not None
                if not (len(classes) > 0 and max(classes) >= max_label):
                    warning(f"[DataSetIndexPartitioner]: Invalid Classes [{classes}], Max Class Must Be Greater Than [{max_label}], Set As Default")
                    raise ValueError
                if not isinstance(classes, np.ndarray):
                    classes = np.array(classes, dtype=np.int16)
            except Exception:
                classes = np.arange(max_label + 1, dtype=np.int16)
            self.classes = classes
            # data_indices_array
            try:
                assert isinstance(data_indices_array, np.ndarray)
                if len(data_indices_array) != num_data:
                    warning(f"[DataSetIndexPartitioner]: New Data Indices Array Length [{len(data_indices_array)}] Must Be Same As Labels Array Length [{num_data}], Set As Default")
                    raise ValueError
            except Exception:
                data_indices_array = np.arange(num_data)
            self.data_indices_array = data_indices_array.astype(np.int64)

        except Exception as e:
            raise ValueError(trace_exc("[DataSetIndexPartitioner] Initialize Error", e))

        # categorize data index based on class. Shape as [num_class, ...]
        self.categorized_indices_arrays: list[NDArray[np.int64]] = [self.data_indices_array[self.__labels_array == label] for label in self.classes]

    def group_label(self, labels_groups: Iterable[Union[Iterable[int], int]]):
        r"""
        Group the data index based on each group of labels.

        NOTE: Labels from different groups are allowed to overlap with each other.

        Parameters
        ----------
            labels_groups : Iterable[Union[Iterable[int], int]]
                The labels for each group.
                - `Iterable[int]`: A group have multiple labels;
                - `int`: A group have a single label.

        Returns
        -------
            (list[np.ndarray], np.ndarray)
                - _list[np.ndarray]_: A list of grouped data indices arrays categorized by labels groups;
                - _np.ndarray_: Remaining indices array.

        Raises
        ------
            ValueError
        """
        try:
            # checking
            assert labels_groups, "No Labels Groups"

            remain_labels = self.classes
            con_indices_array_list: list[NDArray[np.int64]] = []
            for labels in labels_groups:
                # for each group

                try:
                    # labels_array
                    labels_array = mth.deduplicate([labels] if isinstance(labels, int) else labels).astype(np.int16)

                    group_indices_array = np.concatenate([self.categorized_indices_arrays[label] for label in labels_array], dtype=np.int64)
                    con_indices_array_list.append(group_indices_array)
                    # update remain
                    remain_labels = mth.seq_exclude(remain_labels, labels_array)
                except Exception as e:
                    raise ValueError(trace_exc(f"Data Index Group By Labels [{labels}] Error", e))

            if len(remain_labels) == 0:
                # no remain
                remain_indices_array = np.array([])
            else:
                remain_indices_array = np.concatenate([self.categorized_indices_arrays[label] for label in remain_labels])

            return con_indices_array_list, remain_indices_array.astype(np.int64)

        except Exception as e:
            raise ValueError(trace_exc(f"Data Index Group By Labels Groups [{labels_groups}] Error", e))

    def split_label_ratio(self, ratios: Iterable[Union[int, float, Iterable[Union[int, float]]]], target_labels: Iterable[int] = set()):
        r"""
        Split the data index into groups based on the ratio of each target label.

        Parameters
        ----------
            ratios : Iterable[Union[int, float, Iterable[Union[int, float]]]]
                The split ratio or number of each target label per group. i.e.: `[group_1, group_2, ...]`.

                For each `group`, the ratio is like:
                1. `[target_label_1_ratio, target_label_2_ratio, ...]`, the length must be equal to the number of `target_labels`;
                2. A uniform `label_ratio` for all target labels.

                For each `label_ratio`:
                - `<= 1.0`: Ratio of target data;
                - `> 1.0`: Amount of target data.

            target_labels : Iterable[int], default to `set()`
                The target labels for the split.
                - `NOT empty`: Only the specified labels will be split;
                - `empty`: All labels (based on `num_classes`) of data will be split.

        Returns
        -------
            (list[np.ndarray], np.ndarray)
                - _list[np.ndarray]_: A list of splited data indices arrays categorized by ratio number;
                - _np.ndarray_: Remaining indices array.

        Raises
        ------
            ValueError
        """
        # target_labels_array, shape as [num_class]
        target_labels = list(target_labels)
        if target_labels:
            target_labels_array = mth.deduplicate(target_labels).astype(np.int16)
            target_labels_str = str(target_labels)
        else:
            target_labels_array = self.classes
            target_labels_str = "All"

        try:
            # ratios_array, shape as [num_group, num_class]
            try:
                groups_ratios_list = []
                for group_index, ratio in enumerate(ratios):
                    # for each group
                    if isinstance(ratio, (int, float)):
                        # as uniform ratio
                        assert ratio > 0.0, f"Uniform Ratio [{ratio}] For Group[{group_index}] Must Be Greater Than [0.0]"
                        ratios_list = [ratio] * len(target_labels_array)
                    else:
                        # as label ratio
                        ratios_list = np.array(ratio)
                        assert (ratios_list >= 0.0).all(), f"All Ratios {ratios_list} For Group[{group_index}] Must Be Greater Than Or Equal To [0.0]"
                        assert len(ratios_list) == len(target_labels_array), f"The Length Of Ratios For Group[{group_index}: {ratio}] Must Be Equal To The Number Of Target Labels[{len(target_labels_array)}]"
                    groups_ratios_list.append(ratios_list)
                ratios_array = np.array(groups_ratios_list, dtype=np.float64)
            except Exception as e:
                raise ValueError(trace_exc("Rations Array Get Error", e))

            groups_indices_arrays_list: list[list[NDArray[np.int64]]] = [[] for _ in ratios_array]
            remain_data_indices = self.data_indices_array

            label_ratios_array: NDArray[np.float64]
            for label, label_ratios_array in zip(target_labels_array, ratios_array.T):
                # for each target label

                label = int(label)
                label_indices_array = self.categorized_indices_arrays[label]
                num_label_data = len(label_indices_array)
                if num_label_data > 0:
                    # for indices array of each target label

                    ratio_filter = label_ratios_array <= 1.0
                    ideal_num_remain_data = round(num_label_data - (sum(label_ratios_array[ratio_filter]) * num_label_data + sum(label_ratios_array[~ratio_filter])))
                    label_groups_amount = np.where(ratio_filter, label_ratios_array * num_label_data, label_ratios_array).astype(np.int64)
                    cur_num_remain_data = int(num_label_data - label_groups_amount.sum())

                    if cur_num_remain_data < 0:
                        warning(f"The Total Amount Of Data In Label [{label}: {list(label_ratios_array)}] To Be Split: [{'+'.join([str(round(amount, 4)) for amount in label_groups_amount])}] Is Greater Than The Maximum Value [{num_label_data}]", dim=True)
                    if cur_num_remain_data > ideal_num_remain_data:
                        random_indices = np.random.choice(len(label_groups_amount), cur_num_remain_data - ideal_num_remain_data, replace=False)
                        label_groups_amount[random_indices] += 1

                    group_class_indices_arrays_list = np.split(
                        label_indices_array,
                        np.cumsum(label_groups_amount, dtype=np.int64)
                    )

                    for group_class_indices_array, group_indices_arrays_list in zip(group_class_indices_arrays_list, groups_indices_arrays_list):
                        # for class indices array and indices arrays list of each group

                        # save indices array in indices array list
                        group_indices_arrays_list.append(group_class_indices_array)

                        # delete the indices in remain indices array
                        remain_data_indices = mth.seq_exclude(remain_data_indices, group_class_indices_array)

            # return a list of concatenate arrays in groups_indices_arrays_list for each group
            return [np.concatenate(group_indices_arrays_list, dtype=np.int64) for group_indices_arrays_list in groups_indices_arrays_list], remain_data_indices.astype(np.int64)

        except Exception as e:
            raise ValueError(trace_exc(f"Data Index Split For {target_labels_str} Category By Ratio [{ratios}] Error", e))

    def group_IID(self, num_groups: int):
        r"""
        Group the data index based on `IID` distribution.

        Parameters
        ----------
            num_groups : int
                Number of groups to be partitioned.

        Returns
        -------
            list[np.ndarray]
                A list of partitioned data indices arrays categorized by group.

        Raises
        ------
            ValueError
        """
        try:
            self.__check_num_groups(num_groups)

            groups_indices_arrays_list: list[list[NDArray[np.int64]]] = [[] for _ in range(num_groups)]

            # partition all indices of each class equally to all groups
            for class_indices_array in self.categorized_indices_arrays:
                # for indices array of each class

                for group_class_indices_array, group_indices_arrays_list in zip(np.array_split(class_indices_array, num_groups), groups_indices_arrays_list):
                    # for class indices array and indices arrays list of each group

                    # save indices array in indices array list
                    group_indices_arrays_list.append(group_class_indices_array)

            # return a list of concatenate arrays in groups_indices_arrays_list for each group
            return [np.concatenate(group_indices_arrays_list, dtype=np.int64) for group_indices_arrays_list in groups_indices_arrays_list]

        except Exception as e:
            raise ValueError(trace_exc("IID Partition Error", e))

    def group_label_skew_dirichlet(self, num_groups: int, alpha: Union[float, int]):
        r"""
        Group the data index based on `label distribution skew` Dirichlet distribution (`Non-IID`).

        Parameters
        ----------
            num_groups : int
                Number of groups to be partitioned.

            alpha : Union[float, int]
                The alpha for Dirichlet distribution.

        Returns
        -------
            list[np.ndarray]
                A list of partitioned data indices arrays categorized by group.

        Raises
        ------
            ValueError
        """
        try:
            # initialization of group_IDs_arange
            group_IDs_arange = self.__check_num_groups(num_groups)
            # FIXME type
            groups_indices_arrays_list: list[list[np.ndarray]] = [[] for _ in range(num_groups)]

            # the distribution proportion for each class
            dist_prop = self.__get_dist_prop(num_groups=num_groups, alpha=alpha, size=len(self.classes))

            for label, class_indices_array in enumerate(self.categorized_indices_arrays):
                # for indices array of each class

                # the select group ID for each index in class indices array
                class_group_IDs_array = np.random.choice(
                    group_IDs_arange,
                    size=len(class_indices_array),
                    p=dist_prop[label],
                    replace=True
                )

                for group_ID, group_indices_arrays_list in enumerate(groups_indices_arrays_list, start=1):
                    # for indices arrays list of each group

                    # save filtered data indices of the same group in indices array list
                    group_indices_arrays_list.append(class_indices_array.compress(class_group_IDs_array == group_ID))

            # return a list of concatenate arrays in groups_indices_arrays_list for each group
            return [np.concatenate(group_indices_arrays_list, dtype=np.int64) for group_indices_arrays_list in groups_indices_arrays_list]

        except Exception as e:
            raise ValueError(trace_exc("Label Skew Dirichlet Partition Error", e))

    # FUTURE
    def group_label_skew_quantity(self):
        """
        Non-IID, Label Distribution Skew, Quantity-based label imbalance
        """
        raise NotImplementedError

    def group_quantity_skew_dirichlet(self, num_groups: int, alpha: Union[float, int]):
        r"""
        Group the data index based on `quantity distribution skew` Dirichlet distribution (`Non-IID`).

        Parameters
        ----------
            num_groups : int
                Number of groups to be partitioned.

            alpha : Union[float, int]
                The alpha for Dirichlet distribution.

        Returns
        -------
            list[np.ndarray]
                A list of partitioned data indices arrays categorized by group

        Raises
        ------
            ValueError
        """
        try:
            # initialization of group_IDs_arange
            group_IDs_arange = self.__check_num_groups(num_groups)

            # the distribution proportion for each index
            dist_prop = self.__get_dist_prop(num_groups=num_groups, alpha=alpha)

            # the select group ID for each index
            group_IDs_array = np.random.choice(
                group_IDs_arange,
                size=len(self.data_indices_array),
                p=dist_prop[0],
                replace=True
            )

            groups_indices_arrays: list[NDArray[np.int64]] = []
            for group_ID in group_IDs_arange:
                # for each group

                # save filtered data indices of the same group in groups indices arrays
                groups_indices_arrays.append(self.data_indices_array.compress(group_IDs_array == group_ID))

            return groups_indices_arrays

        except Exception as e:
            raise ValueError(trace_exc("quantity Skew Dirichlet Partition Error", e))

    @staticmethod
    def __check_num_groups(__num_groups: int):
        r"""
        Check the number of groups.

        Parameters
        ----------
            __num_groups : int
                Number of groups to be partitioned.

        Returns
        -------
            np.ndarray
                A range array of group IDs.

        Raises
        ------
            AssertionError
                Invalid `__num_groups`.
        """
        # checking number of groups
        assert isinstance(__num_groups, int) and __num_groups > 0, f"Invalid Number Of Blocks [{__num_groups}]"

        return np.arange(1, __num_groups + 1, dtype=np.int64)

    @staticmethod
    def __get_dist_prop(num_groups: int, alpha: float, size: int = 1):
        r"""
        Get the distribution proportions of each group for given size under dirichlet distribution.

        Parameters
        ----------
            num_groups : int
                Number of groups to be partitioned.

            alpha : float
                The alpha for dirichlet distribution.

            size : int, default to `1`
                The size of distribution proportions.

        Returns
        -------
            np.ndarray
                A numpy ndarray for distribution proportions for each group, shape as `[size, num_groups]`.

        Raises
        ------
            ValueError
        """
        try:
            alpha = float(alpha)
            assert alpha > 0.0, "Invalid Alpha For Dirichlet Distribution"

            return np.random.dirichlet([alpha] * num_groups, size)

        except Exception as e:
            raise ValueError(trace_exc("Get Distribution Proportions For Each Class Error", e))

    @property
    def category_counts(self):
        r"""
        Categorized data counts based on class. Shape as `{label: count, ...}`.
        """
        return {label: len(indices) for label, indices in enumerate(self.categorized_indices_arrays)}
