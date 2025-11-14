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
