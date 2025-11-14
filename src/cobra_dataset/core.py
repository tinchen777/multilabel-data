# -*- coding: utf-8 -*-
# Python version: 3.9
# @TianZhen

from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from numpy.typing import NDArray
from cobra_log import (info, warning, error, trace_exc)
from typing import (Any, Union, Optional, Literal, Callable, Iterable, overload)

from . import wenger as wg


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
