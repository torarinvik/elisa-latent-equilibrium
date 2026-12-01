"""Epoch loops for a population: every network trains on its own sequence, pass after pass."""
from math import inf, isfinite
from operator import index
from random import Random
from time import perf_counter

from ._workflow import FitHistory, _chunk, _reordered, _repeat


def _spread(epoch, epochs, history):
    """One line with a pass's lowest, mean and highest loss, its mean validation loss, and its time."""
    losses = history[-1]
    line = (f"epoch {epoch + 1}/{epochs}: loss {min(losses):.6g} lowest, {sum(losses) / len(losses):.6g} mean, "
            f"{max(losses):.6g} highest")
    line += f", validation {_mean(history.validation[-1]):.6g} mean" if history.validation else ""
    return line + f", {history.seconds[-1]:.3g} s"


def _mean(losses):
    return sum(losses) / len(losses)


class PopulationFitting:
    """Adds `fit` to `GLEPopulation`, built on `train`, `evaluate` and `state_dicts`."""

    def fit(self, inputs, targets, *, epochs, dt, tau_m, tau_r, eta, chunk_steps=None, schedule=None,
            reset_each_epoch=True, callback=None, validation=None, patience=None, restore_best=False,
            shuffle=False, hold=1, seed=0, verbose=False, checkpoint=None, repeat=1, **settings):
        """Train every network for `epochs` passes over its sequence and return each pass's mean losses.

        The arguments work as MultilayerGLE.fit describes, with one sequence
        per network as `train` takes them. Each entry of the returned
        FitHistory holds one mean loss per network, and callback(epoch,
        losses) stops training by returning False. verbose=True prints each
        pass's lowest, mean and highest loss. shuffle=True puts every
        network's sequence in the same new order each pass.

        validation, an (inputs, targets) pair with one sequence per network,
        is evaluated from rest after each pass; its entries hold one loss per
        network. Patience, restore_best, a schedule's observe(loss) and a
        checkpoint with validation data follow the mean validation loss over
        the networks, and the mean training loss without it. checkpoint, a
        path, is saved after each pass, or after each new best with
        validation data. With repeat=n each frame lasts n steps.
        """
        epochs = index(epochs)
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        if validation is None and (patience is not None or restore_best):
            raise ValueError("patience and restore_best need validation data")
        if patience is not None and index(patience) < 1:
            raise ValueError("patience must be at least 1")
        sources, wanted, given = self._sequences(inputs, targets)
        if given == 0:
            raise ValueError("targets must contain at least one frame")
        repeat, hold = _repeat(repeat), index(hold)
        if hold < 1 or given % hold:
            raise ValueError("hold must be at least 1 and divide the number of frames")
        length = given * repeat if chunk_steps is None else index(chunk_steps)
        if length < 1:
            raise ValueError("chunk_steps must be at least 1")
        history, best_state, waited = FitHistory(), None, 0
        for epoch in range(epochs):
            started = perf_counter()
            if reset_each_epoch:
                self.reset_state()
            epoch_sources, epoch_wanted = sources, wanted
            if shuffle:
                epoch_sources, epoch_wanted = self._shuffled(sources, wanted, given // hold, hold, index(seed) + epoch)
            settings_now = dict(settings, dt=dt, tau_m=tau_m, tau_r=tau_r,
                                eta=eta if schedule is None else schedule(epoch))
            history.append(self._fit_pass(epoch_sources, epoch_wanted, given * repeat, length, repeat, settings_now))
            if not all(map(isfinite, history[-1])):
                raise FloatingPointError(f"a loss became {history[-1]} at epoch {epoch}; lower eta")
            if validation is not None:
                history.validation.append(self.evaluate(*validation, dt=dt, tau_m=tau_m, tau_r=tau_r, from_rest=True,
                                                        threads=settings.get("threads"), repeat=repeat))
                if _mean(history.validation[-1]) < min(map(_mean, history.validation[:-1]), default=inf):
                    history.best_epoch, waited = epoch, 0
                    best_state = self.state_dicts() if restore_best else None
                else:
                    waited += 1
            history.seconds.append(perf_counter() - started)
            if hasattr(schedule, "observe"):
                schedule.observe(_mean(history.validation[-1] if validation is not None else history[-1]))
            if checkpoint is not None and (validation is None or history.best_epoch == epoch):
                self.save(checkpoint)
            if verbose:
                print(_spread(epoch, epochs, history))
            if callback is not None and callback(epoch, history[-1]) is False:
                break
            if patience is not None and waited >= patience:
                break
        if best_state is not None:
            self.load_state_dicts(best_state)
        return history

    def _shuffled(self, sources, wanted, blocks, hold, seed):
        """Every network's inputs and targets in one new order, `hold` frames at a time."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        order = list(range(blocks))
        Random(seed).shuffle(order)
        return ([_reordered(source, order, hold, batch * width) for source in sources],
                [_reordered(target, order, hold, batch * outputs) for target in wanted])

    def _fit_pass(self, sources, wanted, steps, length, repeat, settings):
        """Train every network on its sequence in chunks of `length` steps and return each one's mean loss."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        totals = [0.0] * self._count
        for start in range(0, steps, length):
            stop = min(start + length, steps)
            losses = self.train([_chunk(source, start, stop, batch, width, repeat) for source in sources],
                                [_chunk(target, start, stop, batch, outputs, repeat) for target in wanted],
                                **settings)
            totals = [total + loss * (stop - start) for total, loss in zip(totals, losses)]
        return tuple(total / steps for total in totals)
