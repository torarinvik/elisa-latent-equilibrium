"""Targets for classification and measures of how well rates match them."""
from math import log
from operator import index


def _rows(values, name):
    """A matrix of rates as a list of rows, taking the last step of a (steps, batch, width) view."""
    rows = values.tolist() if isinstance(values, memoryview) else [list(row) for row in values]
    if rows and rows[0] and isinstance(rows[0][0], list):
        rows = rows[-1]
    if not rows:
        raise ValueError(f"{name} must hold at least one row")
    return rows


def one_hot(labels, classes):
    """One row per label with 1 at the label's class and 0 elsewhere."""
    classes = index(classes)
    if classes < 1:
        raise ValueError("classes must be positive")
    rows = []
    for position, label in enumerate(labels):
        label = index(label)
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
        rows.append([1.0 if column == label else 0.0 for column in range(classes)])
    return rows


def accuracy(rates, labels):
    """The fraction of rows whose largest rate is at the row's label.

    rates is a (batch, classes) matrix, or a (steps, batch, classes) view
    such as `predict` returns, whose last step is used.
    """
    rows = _rows(rates, "rates")
    predicted, labels = _predicted(rows, labels)
    return sum(guess == label for guess, label in zip(predicted, labels)) / len(rows)


def _predicted(rows, labels):
    """Each row's class with the largest rate, beside the labels as integers."""
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    return [max(range(len(row)), key=row.__getitem__) for row in rows], labels


def confusion_matrix(rates, labels):
    """Counts of each label against each predicted class, as rows by label and columns by prediction.

    Takes the same shapes as `accuracy`; the prediction is the class with
    the largest rate.
    """
    rows = _rows(rates, "rates")
    predicted, labels = _predicted(rows, labels)
    classes = len(rows[0])
    counts = [[0] * classes for _ in range(classes)]
    for position, (label, guess) in enumerate(zip(labels, predicted)):
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
        counts[label][guess] += 1
    return counts


def cross_entropy(rates, labels, *, floor=1e-12):
    """The mean negative log of the rate each row gives its label, for softmax outputs.

    Takes the same shapes as `accuracy`. Rates below floor count as floor,
    so a confident mistake costs a large but finite amount.
    """
    rows = _rows(rates, "rates")
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    return -sum(log(max(row[label], floor)) for row, label in zip(rows, labels)) / len(rows)
