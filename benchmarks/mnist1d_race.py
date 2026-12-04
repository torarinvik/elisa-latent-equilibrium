"""Train the MNIST-1D network to held-out accuracy with the library and with backpropagation in PyTorch, on one GPU.

Run with python -m benchmarks.mnist1d_race --data mnist1d_data.pkl --arm ARM
after building the library for the device, in an environment that has
PyTorch. The data file is the MNIST-1D dataset's pickle (arrays x, y,
x_test and y_test); each 40-sample signal is stretched to `steps` steps and
shown one value per step, and a sequence's class is that of the output
rates averaged over its steps.

The network is that of benchmarks/compare_backprop.py. The arms:

- newton: the library's whole-sequence Gauss-Newton rule (EVLE-N), a probe
  every fourth update unless --probe-every says otherwise, an inversion
  after every probe unless --invert-every says otherwise, each Kronecker
  factor whole unless --curvature-block names the rows of its diagonal
  blocks, its step bound 0.02 * sqrt(53 / width);
- fisher: the newton arm's step and settings with the empirical Fisher as
  its curvature, whose factors fold the update's own gradient where the
  newton arm's fold a probe's;
- adam: the library's whole-sequence credit with Adam;
- torch: backpropagation through time in PyTorch with a fused Adam step,
  compiled, in half precision where --half is given, the gradient's norm
  clipped to --clip where that is positive. Its loss is the cross-entropy's
  mean over every step and sample, as mixed precision is used in practice:
  with the sum, half precision learns less from each update than single
  precision does, and with the mean it learns as much.

Every arm's learning rate follows one cosine over the run's updates. Both
keep the training set on the GPU and pick each batch's sequences there.
The library takes `--sequences` updates in one call of `train_examples`,
each batch a sequence of its own with its own learning rate; PyTorch takes
one update at a time. The held-out accuracy is scored on all 1,000 held-out
sequences at evenly spaced points; training seconds exclude scoring, and
each arm's first update, where kernels load and PyTorch compiles, is timed
apart.
"""
import argparse
import json
from math import cos, pi, sqrt
import pickle
from time import perf_counter

import numpy as np
import torch

from benchmarks.backprop_reference import ProspectiveNetwork
from benchmarks.compare_backprop import CLASSES, STEP, TIME, build

SCORING_BATCH = 100


def stretched(samples, steps):
    """Each row linearly interpolated to `steps` points, as float32 of shape (rows, steps)."""
    place = np.linspace(0, samples.shape[1] - 1, steps)
    left = np.minimum(place.astype(int), samples.shape[1] - 2)
    return (samples[:, left] + (place - left) * (samples[:, left + 1] - samples[:, left])).astype(np.float32)


def batches(rng, count, batch):
    """Endless batches of the numbers of `count` training sequences, each number once an epoch."""
    while True:
        order = rng.permutation(count)
        for first in range(0, len(order) - batch + 1, batch):
            yield order[first:first + batch]


class LibraryArm:
    """The library's whole-sequence rule: curvature steps, the Gauss-Newton matrix's or the empirical Fisher's, or
    Adam."""

    # The optimizer of each arm that steps along a curvature.
    CURVATURES = {"newton": "gauss_newton", "fisher": "empirical_fisher"}

    def __init__(self, arguments, seed, train, labels):
        self.arguments, self.curvature = arguments, self.CURVATURES.get(arguments.arm)
        self.model = build(arguments.width, arguments.depth, arguments.batch, arguments.device, seed)
        self.bound = 0.02 * sqrt(53 / arguments.width)
        # The network scores sequences in batches of its own size, from a fresh state each time.
        self.scoring_batch = arguments.batch
        # Every training sequence and its targets, each sample's class one-hot at every step, kept on the device.
        targets = np.broadcast_to(np.eye(CLASSES, dtype=np.float32)[labels][:, None, :],
                                  (len(labels), arguments.steps, CLASSES))
        self.examples = self.model.keep_examples(train[:, :, None], targets)

    def updates(self, batches, shares):
        """One update per batch, each with its share of the learning rate, in one call."""
        options = dict(matrix_precision=self.arguments.matrix_precision, **TIME)
        if self.curvature is not None:
            return self.model.train_examples(self.examples, np.stack(batches), optimizer=self.curvature,
                                             eta=list(shares), damping=0.01, damping_floor=0.01,
                                             step_bound=self.bound, probe_every=self.arguments.probe_every,
                                             curvature_block=self.arguments.curvature_block,
                                             invert_every=self.arguments.invert_every, **options)
        return self.model.train_examples(self.examples, np.stack(batches), optimizer="adam",
                                         eta=[self.arguments.rate * share for share in shares], **options)

    def correct(self, frames, labels):
        """How many of a scoring batch's sequences the time-averaged output classifies right."""
        self.model.reset_state()
        rates = np.asarray(self.model.run_blocks(frames, block=frames.shape[0],
                                                 matrix_precision=self.arguments.matrix_precision, **TIME))
        self.model.reset_state()
        return int(np.sum(rates.mean(axis=0).argmax(axis=1) == labels))


class TorchArm:
    """Backpropagation through time and a fused Adam step on the same network, compiled."""

    def __init__(self, arguments, seed, train, labels):
        self.arguments, self.device = arguments, arguments.device
        # Every training sequence, (steps, sequences), and its class, kept on the device.
        self.train = torch.from_numpy(np.ascontiguousarray(train.T)).to(self.device)
        self.labels = torch.from_numpy(labels).to(self.device)
        checkpoint = build(arguments.width, arguments.depth, arguments.batch, "cpu", seed).state_dict()
        self.network = ProspectiveNetwork(checkpoint, dt=STEP, steps=arguments.steps, device=self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=arguments.rate, fused=True)
        self.scaler = torch.amp.GradScaler(self.device, enabled=arguments.half)
        self.loss = torch.compile(lambda inputs, labels: self.network.loss(inputs, labels, reduction="mean"))
        self.forward = torch.compile(self.network.forward)
        self.scoring_batch = SCORING_BATCH

    def updates(self, batches, shares):
        """One update per batch, each with its share of the learning rate."""
        return [self.update(torch.from_numpy(chosen).to(self.device), share)
                for chosen, share in zip(batches, shares)]

    def update(self, chosen, share):
        for group in self.optimizer.param_groups:
            group["lr"] = self.arguments.rate * share
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.arguments.half):
            loss = self.loss(self.train[:, chosen, None], self.labels[chosen])
        self.scaler.scale(loss).backward()
        if self.arguments.clip > 0:
            # The scaler's scale comes off the gradient before its norm is measured.
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.arguments.clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.item()

    @torch.no_grad()
    def correct(self, frames, labels):
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.arguments.half):
            potentials = self.forward(torch.from_numpy(frames).to(self.device))
        classes = torch.softmax(potentials.float(), dim=-1).mean(dim=0).argmax(dim=1).cpu().numpy()
        return int(np.sum(classes == labels))


def held_out(arm, held, labels):
    """The arm's accuracy on the held-out sequences that fill whole scoring batches: all 1,000 for batches that
    divide it."""
    size = arm.scoring_batch
    scored = len(held) // size * size
    return sum(arm.correct(np.ascontiguousarray(held[first:first + size].T[:, :, None]), labels[first:first + size])
               for first in range(0, scored, size)) / scored


def run(arguments, seed, data):
    """One seed's run: its first update's seconds, and (updates, training seconds, held-out accuracy) at each mark."""
    train, labels, held, held_labels = data
    arm = (TorchArm if arguments.arm == "torch" else LibraryArm)(arguments, seed, train, labels)
    stream = batches(np.random.default_rng(seed), len(train), arguments.batch)
    marks = sorted({round(arguments.updates * (place + 1) / arguments.evaluations)
                    for place in range(arguments.evaluations)})
    started = perf_counter()
    arm.updates([next(stream)], [1.0])
    first, training, history, done = perf_counter() - started, 0.0, [], 1
    while done < arguments.updates:
        # A call never runs past the next scoring mark.
        count = min(arguments.sequences, next(mark for mark in marks if mark > done) - done)
        shares = [0.5 * (1.0 + cos(pi * (update - 1) / arguments.updates))
                  for update in range(done + 1, done + count + 1)]
        started = perf_counter()
        arm.updates([next(stream) for _ in range(count)], shares)
        training += perf_counter() - started
        done += count
        if done in marks or training > arguments.seconds:
            history.append({"updates": done, "seconds": training, "held_out": held_out(arm, held, held_labels)})
            print(f"  seed {seed} updates {done:6d} seconds {training:7.1f} held-out {history[-1]['held_out']:.3f}",
                  flush=True)
        if training > arguments.seconds:
            break
    return {"seed": seed, "first_update_seconds": first, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="the MNIST-1D pickle")
    parser.add_argument("--arm", choices=("newton", "fisher", "adam", "torch"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=53)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--updates", type=int, default=6400)
    parser.add_argument("--sequences", type=int, default=32, help="the library's updates in one call")
    parser.add_argument("--rate", type=float, default=3e-3, help="Adam's learning rate at the start of the cosine")
    parser.add_argument("--half", action="store_true", help="PyTorch's products in half precision")
    parser.add_argument("--clip", type=float, default=0.0,
                        help="the norm PyTorch's gradient is clipped to before each step, or 0 for no clipping")
    parser.add_argument("--matrix-precision", default="single", choices=("single", "half", "plain_half"),
                        help="the library's span products")
    parser.add_argument("--probe-every", type=int, default=4,
                        help="Gauss-Newton's updates from one probe and inversion of the curvature to the next")
    parser.add_argument("--curvature-block", type=int, default=0,
                        help="the rows of each diagonal block Gauss-Newton keeps of a factor, or 0 for whole factors")
    parser.add_argument("--invert-every", type=int, default=1,
                        help="Gauss-Newton's probes from one inversion of the curvature to the next")
    parser.add_argument("--evaluations", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=280.0, help="training seconds after which a seed stops")
    parser.add_argument("--seeds", default="0-0", help="a range such as 0-2")
    parser.add_argument("--output", help="a JSON file for the results")
    arguments = parser.parse_args()
    with open(arguments.data, "rb") as file:
        data = pickle.load(file)
    sliced = (stretched(data["x"], arguments.steps), np.asarray(data["y"]),
              stretched(data["x_test"], arguments.steps), np.asarray(data["y_test"]))
    first, last = (int(part) for part in arguments.seeds.split("-"))
    print(vars(arguments), flush=True)
    runs = [run(arguments, seed, sliced) for seed in range(first, last + 1)]
    finals = [entry["history"][-1]["held_out"] for entry in runs]
    print(f"{arguments.arm}: held-out {np.mean(finals):.3f} over {len(finals)} seeds, "
          f"{np.mean([entry['history'][-1]['seconds'] for entry in runs]):.1f} s of training a seed", flush=True)
    if arguments.output:
        with open(arguments.output, "w") as file:
            json.dump({"settings": vars(arguments), "runs": runs}, file, indent=1)


if __name__ == "__main__":
    main()
