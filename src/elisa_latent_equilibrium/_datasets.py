"""Turning a dataset of separate samples into the frames a network trains on, and reading results back."""
from array import array
from operator import index


def _rows(samples, name):
    rows = [list(row) for row in samples]
    if not rows:
        raise ValueError(f"{name} must hold at least one sample")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError(f"every sample in {name} must have the same, positive width")
    return rows


def _positive(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def present(samples, batch, steps, *, drop_last=False):
    """Frames that hold each batch of samples for `steps` steps, shaped (frames, batch, width).

    The samples fill the batch's rows in order, one batch after another. A
    last batch with fewer samples than rows is filled from the start of the
    samples again, or left out with drop_last=True.
    """
    rows = _rows(samples, "samples")
    batch, steps = _positive(batch, "batch"), _positive(steps, "steps")
    rounds = len(rows) // batch if drop_last else -(-len(rows) // batch)
    if rounds == 0:
        raise ValueError("drop_last leaves no batch: there are fewer samples than rows in a batch")
    width = len(rows[0])
    values = array("f")
    for round_number in range(rounds):
        frame = array("f", (value for row in range(batch)
                            for value in rows[(round_number * batch + row) % len(rows)]))
        values.extend(frame * steps)
    return memoryview(values).cast("B").cast("f", (rounds * steps, batch, width))


def final_rates(rates, steps, count=None):
    """Each sample's rates at the last step it was held, in the order `present` took the samples.

    `rates` has the shape `predict` returns. `count` keeps the first that
    many rows, dropping those a last, filled batch repeated.
    """
    steps = _positive(steps, "steps")
    frames = rates.tolist() if isinstance(rates, memoryview) else [[list(row) for row in frame] for frame in rates]
    if not frames or len(frames) % steps:
        raise ValueError("rates must hold a whole number of held batches")
    rows = [row for last in range(steps - 1, len(frames), steps) for row in frames[last]]
    return rows if count is None else rows[:index(count)]
