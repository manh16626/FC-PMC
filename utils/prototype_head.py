"""Streaming prototype directions for a cosine classifier."""

import numpy as np


def cosine_prototype_directions(batches, first_class, class_count, feature_dim, eps=1e-12):
    """Return one unit direction per current-task class.

    ``batches`` yields ``(features, labels)`` pairs from *current-task training
    images* encoded by the model at the beginning of the task.  Feature rows
    are normalized before averaging to match RSIAT's cosine classifier.
    The function never keeps individual feature rows after a batch is reduced.
    """
    if class_count <= 0 or feature_dim <= 0 or first_class < 0 or eps <= 0:
        raise ValueError("invalid prototype dimensions or epsilon")

    sums = np.zeros((class_count, feature_dim), dtype=np.float64)
    counts = np.zeros(class_count, dtype=np.int64)

    for features, labels in batches:
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels)
        if features.ndim != 2 or features.shape[1] != feature_dim:
            raise ValueError("unexpected feature shape")
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError("features and labels must have matching rows")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("prototype labels must be integer class indices")
        labels = labels.astype(np.int64, copy=False)
        if not np.isfinite(features).all():
            raise ValueError("prototype features contain NaN or infinity")
        if (labels < first_class).any() or (labels >= first_class + class_count).any():
            raise ValueError("prototype loader included a class outside the current task")

        feature_norms = np.linalg.norm(features, axis=1)
        if (feature_norms <= eps).any():
            raise ValueError("prototype loader produced a zero feature vector")
        unit_features = features / feature_norms[:, None]
        local_labels = labels - first_class
        np.add.at(sums, local_labels, unit_features)
        np.add.at(counts, local_labels, 1)

    if (counts == 0).any():
        missing = np.flatnonzero(counts == 0) + first_class
        raise ValueError(f"no training images for class(es) {missing.tolist()}")

    means = sums / counts[:, None]
    mean_norms = np.linalg.norm(means, axis=1)
    if (mean_norms <= eps).any() or not np.isfinite(mean_norms).all():
        raise ValueError("class prototype has no stable cosine direction")
    directions = means / mean_norms[:, None]
    return directions.astype(np.float32), counts
