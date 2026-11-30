"""Compare synchronized CPU and GPU regression on the same host."""
import argparse
from array import array
import platform
from random import Random
from statistics import median
from time import perf_counter

from elisa_latent_equilibrium import DenseGLE, MultilayerGLE


def measure(device, batch, widths, steps):
    random = Random(177)
    reference = MultilayerGLE(DenseGLE(batch, width, outputs,
                                       [random.uniform(-.05, .05) for _ in range(width * outputs)])
                              for width, outputs in zip(widths, widths[1:])).state_dict()

    def chunk(width, scale):
        data = array("f", (random.uniform(-scale, scale) for _ in range(steps * batch * width)))
        return memoryview(data.tobytes()).cast("f", (steps, batch, width))

    inputs, targets = chunk(widths[0], 1.), chunk(widths[-1], .1)
    started = perf_counter()
    trainer = MultilayerGLE.from_state_dict(reference, device=device)
    options = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4, vectorized=device == "cpu")
    trainer.train(inputs, targets, **options)
    first = perf_counter() - started
    timings, execution = [], []
    for _ in range(9):
        started = perf_counter()
        trainer.train(inputs, targets, **options)
        timings.append(perf_counter() - started)
        if trainer.device_metrics is not None:
            execution.append(trainer.device_metrics["seconds"])
    elapsed = median(timings)
    print(f"{device=} {batch=} {widths=} {steps=} first {first * 1000:.2f} ms, "
          f"median {elapsed * 1000:.2f} ms "
          f"[{min(timings) * 1000:.2f}, {max(timings) * 1000:.2f}], "
          f"{steps * batch / elapsed:,.0f} samples/s")
    if execution:
        print(f"  GPU {median(execution) * 1000:.2f} ms, "
              f"{trainer.device_metrics['allocated_bytes'] / 1024:.1f} KiB allocated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    print(platform.platform(), platform.python_version())
    for batch, widths, steps in ((2, (2, 3, 1), 128), (32, (256, 384, 64), 32),
                                 (128, (512, 768, 128), 12)):
        for device in args.devices:
            measure(device, batch, widths, steps)


if __name__ == "__main__":
    main()
