# -*- coding: utf-8 -*-
# Python version: 3.9
# @TianZhen

from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from numpy.typing import NDArray
from cobra_log import (warning, error, trace_exc)
from typing import (Any, Union, Optional, Callable, Iterable)

from . import wenger as wg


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
