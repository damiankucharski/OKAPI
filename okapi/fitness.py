from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

from okapi.globals import to_numpy
from okapi.lib_types import Tensor
from okapi.tree import Tree

if TYPE_CHECKING:
    import torch

_TORCH_INSTALL_MSG = "PyTorch and torchmetrics are required for this fitness metric. Install optional dependencies with `pip install okapi[torch]`."


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(_TORCH_INSTALL_MSG) from exc
    return torch


def _require_torchmetrics_metric(name: str):
    torch = _require_torch()
    try:
        from torchmetrics import classification
    except ImportError as exc:
        raise ImportError(_TORCH_INSTALL_MSG) from exc
    return torch, getattr(classification, name)


def _infer_num_classes(gt: torch.Tensor, task: str) -> int:
    """Infer the number of classes from the ground truth tensor based on the task.

    Args:
        gt: Ground truth tensor.
        task: Classification task type ('binary', 'multiclass', or 'multilabel').

    Returns:
        The inferred number of classes.
    """
    if task == "binary":
        return 1
    elif task == "multiclass":
        return int(gt.max().item() + 1)
    elif task == "multilabel":
        if gt.dim() > 1:
            return gt.shape[1]
        return 1
    else:
        raise ValueError(f"Unknown task type: {task}")


def _validate_classification_gt(gt: torch.Tensor) -> None:
    torch = _require_torch()
    if not torch.all(torch.isfinite(gt)):
        raise ValueError("Classification labels must be finite")
    if gt.is_floating_point() and not torch.all(gt == torch.floor(gt)):
        raise ValueError("Classification labels must be integer class indices")
    if torch.any(gt < 0):
        raise ValueError("Classification labels must be nonnegative integer class indices")


def _prepare_metric_inputs(pred: torch.Tensor, gt_t: torch.Tensor, task: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize prediction/label axes without collapsing the batch axis for N=1."""
    if task == "binary":
        if pred.ndim == 2:
            if pred.shape[1] == 2:
                pred = pred[:, 1]
            elif pred.shape[1] == 1:
                pred = pred[:, 0]
        if gt_t.ndim == 2 and gt_t.shape[1] == 1:
            gt_t = gt_t[:, 0]
    elif task == "multiclass":
        if gt_t.ndim == 2 and gt_t.shape[1] == 1:
            gt_t = gt_t[:, 0]
        elif gt_t.ndim > 1 and gt_t.shape[-1] == 1:
            gt_t = gt_t.squeeze(-1)
    # For multilabel, keep 2D (N, C) intact so single-row batches remain 2D.
    return pred, gt_t.int()


def average_precision_fitness(tree_or_prediction: Tree | Tensor, gt: Tensor, task: Literal["binary", "multiclass", "multilabel"] = "binary") -> float:
    """Calculate the Average Precision (AP) score as a fitness measure using torchmetrics.

    Args:
        tree_or_prediction: Either a Tree object or a prediction tensor directly.
        gt: Ground truth tensor containing labels.
        task: Classification task type ('binary', 'multiclass', or 'multilabel').

    Returns:
        Average Precision score as a float between 0 and 1 (higher is better).
    """
    torch, AveragePrecision = _require_torchmetrics_metric("AveragePrecision")

    with torch.no_grad():
        evaluation = tree_or_prediction.predict() if isinstance(tree_or_prediction, Tree) else tree_or_prediction
        pred = evaluation if isinstance(evaluation, torch.Tensor) else torch.tensor(to_numpy(evaluation))
        gt_t = gt if isinstance(gt, torch.Tensor) else torch.tensor(to_numpy(gt))
        _validate_classification_gt(gt_t)

        num_classes = _infer_num_classes(gt_t, task)
        pred, gt_t = _prepare_metric_inputs(pred, gt_t, task)

        if task == "multiclass":
            metric = AveragePrecision(task=task, num_classes=num_classes)
        elif task == "multilabel":
            metric = AveragePrecision(task=task, num_labels=num_classes)
        else:
            metric = AveragePrecision(task=task)

        return metric(pred, gt_t).item()


def roc_auc_score_fitness(tree_or_prediction: Tree | Tensor, gt: Tensor, task: Literal["binary", "multiclass", "multilabel"] = "binary") -> float:
    """Calculate the Area Under the ROC Curve (AUC-ROC) score using torchmetrics.

    Args:
        tree_or_prediction: Either a Tree object or a prediction tensor directly.
        gt: Ground truth tensor containing labels.
        task: Classification task type ('binary', 'multiclass', or 'multilabel').

    Returns:
        ROC AUC score as a float between 0 and 1 (higher is better).
    """
    torch, AUROC = _require_torchmetrics_metric("AUROC")

    with torch.no_grad():
        evaluation = tree_or_prediction.predict() if isinstance(tree_or_prediction, Tree) else tree_or_prediction
        pred = evaluation if isinstance(evaluation, torch.Tensor) else torch.tensor(to_numpy(evaluation))
        gt_t = gt if isinstance(gt, torch.Tensor) else torch.tensor(to_numpy(gt))
        _validate_classification_gt(gt_t)

        num_classes = _infer_num_classes(gt_t, task)
        pred, gt_t = _prepare_metric_inputs(pred, gt_t, task)

        if task == "multiclass":
            metric = AUROC(task=task, num_classes=num_classes)
        elif task == "multilabel":
            metric = AUROC(task=task, num_labels=num_classes)
        else:
            metric = AUROC(task=task)

        return metric(pred, gt_t).item()


def accuracy_fitness(tree_or_prediction: Tree | Tensor, gt: Tensor, task: Literal["binary", "multiclass", "multilabel"] = "binary") -> float:
    """Calculate the Accuracy score as a fitness measure using torchmetrics.

    Args:
        tree_or_prediction: Either a Tree object or a prediction tensor directly.
        gt: Ground truth tensor containing labels.
        task: Classification task type ('binary', 'multiclass', or 'multilabel').

    Returns:
        Accuracy score as a float between 0 and 1 (higher is better).
    """
    torch, Accuracy = _require_torchmetrics_metric("Accuracy")

    with torch.no_grad():
        evaluation = tree_or_prediction.predict() if isinstance(tree_or_prediction, Tree) else tree_or_prediction
        pred = evaluation if isinstance(evaluation, torch.Tensor) else torch.tensor(to_numpy(evaluation))
        gt_t = gt if isinstance(gt, torch.Tensor) else torch.tensor(to_numpy(gt))
        _validate_classification_gt(gt_t)

        num_classes = _infer_num_classes(gt_t, task)
        pred, gt_t = _prepare_metric_inputs(pred, gt_t, task)

        if task == "multiclass":
            metric = Accuracy(task=task, num_classes=num_classes)
        elif task == "multilabel":
            metric = Accuracy(task=task, num_labels=num_classes)
        else:
            metric = Accuracy(task=task)

        return metric(pred, gt_t).item()


# Convenience partial functions for different classification tasks
average_precision_binary = partial(average_precision_fitness, task="binary")
average_precision_multiclass = partial(average_precision_fitness, task="multiclass")
average_precision_multilabel = partial(average_precision_fitness, task="multilabel")

roc_auc_binary = partial(roc_auc_score_fitness, task="binary")
roc_auc_multiclass = partial(roc_auc_score_fitness, task="multiclass")
roc_auc_multilabel = partial(roc_auc_score_fitness, task="multilabel")

accuracy_binary = partial(accuracy_fitness, task="binary")
accuracy_multiclass = partial(accuracy_fitness, task="multiclass")
accuracy_multilabel = partial(accuracy_fitness, task="multilabel")
