"""Run with python -m benchmarks.multilayer after building the extension."""
from array import array
import cProfile
import platform
from pstats import Stats
from random import Random
from statistics import median
from time import perf_counter
import tracemalloc

from elisa_latent_equilibrium import DenseGLE, MultilayerGLE


def measure(batch, widths, steps=128):
    random = Random(177)
    weights = [[random.uniform(-.05, .05) for _ in range(inputs * outputs)]
               for inputs, outputs in zip(widths, widths[1:])]
    inputs = [array("f", (random.uniform(-1., 1.) for _ in range(batch * widths[0])))
              for _ in range(steps)]
    signals = [array("f", (random.uniform(-.1, .1) for _ in range(batch * widths[-1])))
               for _ in range(steps)]

    def network():
        return MultilayerGLE(DenseGLE(batch, i, o, w)
                             for i, o, w in zip(widths, widths[1:], weights))

    def run(model, record=None):
        return model.run(inputs, signals, dt=.25, tau_m=2., tau_r=1., eta=1e-4,
                         record_layer=record)

    print(f"{batch=} {widths=} {steps=} eta=0.0001 seed=177")
    for record in (None, -1):
        run(network(), record)
        samples = []
        for _ in range(11):
            model = network()
            start = perf_counter()
            run(model, record)
            samples.append(perf_counter() - start)
        elapsed = median(samples)
        model = network()
        tracemalloc.start()
        run(model, record)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"  {record=} {elapsed * 1000:.3f} ms/chunk "
              f"[{min(samples) * 1000:.3f}, {max(samples) * 1000:.3f}], "
              f"{steps / elapsed:,.0f} steps/s, {batch * steps / elapsed:,.0f} samples/s, "
              f"{peak / 1024:.1f} KiB peak traced Python memory")

    model = network()
    profile = cProfile.Profile()
    profile.runcall(run, model)
    Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(9)


if __name__ == "__main__":
    print(platform.platform(), platform.python_version())
    measure(2, (2, 3, 1))
    measure(32, (64, 96, 16))
