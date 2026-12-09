"""Stream finalized Storto heat-flux examples; resume from completed epochs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import time
import h5netcdf
import numpy as np
import jax
import jax.numpy as jnp
import optax
from dataset import FEATURES, TARGETS, example_days, read_example
from fit import initialize, predict, save_model


class Dataset:
    def __init__(self, directory):
        root = Path(directory)
        # The finalizer writes this marker last. Never open the active teacher file.
        norm = (root / 'normalization.json').read_bytes()
        index = (root / 'examples.csv').read_bytes()
        self.meta = json.loads(norm)
        m = self.meta
        if (m['inputs']['names'] != list(FEATURES) or m['targets']['names'] != list(TARGETS)
                or m['normalization_years'] != [2003, 2016] or m['calendar'] != '360_day'):
            raise ValueError('Unexpected dataset schema or normalization years')
        self.source = Path(m['source'])
        stat = self.source.stat()
        self.signature = hashlib.sha256(norm + index + str((stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
        with (root / 'examples.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if [(int(r['day_index']), r['split']) for r in rows] != example_days(21 * 360):
            raise ValueError('Incomplete, duplicated or invalid example index')
        for r in rows:
            if int(r['next_day_index']) != int(r['day_index']) + 1:
                raise ValueError('Invalid target alignment')
        self.days = {fold: [int(r['day_index']) for r in rows if r['split'] == fold]
                     for fold in ('train', 'validation')}
        self.counts = m['split_examples']
        for fold in self.days:
            if sum(int(r['wet_examples']) for r in rows if r['split'] == fold) != self.counts[fold]:
                raise ValueError('Example counts disagree')
        self.stats = (np.asarray(m['inputs']['mean']), np.asarray(m['inputs']['std']),
                      float(m['targets']['mean'][0]), float(m['targets']['std'][0]))
        xm, xs, ym, ys = self.stats
        if xm.shape != (len(FEATURES),) or xs.shape != xm.shape or not all(np.isfinite(a).all() for a in self.stats) or np.any(xs <= 0) or ys <= 0:
            raise ValueError('Invalid normalization')
        self.source_stamp = (stat.st_size, stat.st_mtime_ns)

    def batches(self, fold, size, rng=None):
        if fold not in self.days:
            raise ValueError('Only training and validation are read during fitting')
        stat = self.source.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.source_stamp:
            raise ValueError('Teacher changed after dataset finalization')
        days = self.days[fold] if rng is None else rng.permutation(self.days[fold])
        with h5netcdf.File(self.source, 'r') as f:
            if len(f.dimensions['day']) != 21 * 360 or str(f['time'].attrs['units']) != 'days since 2000-01-01':
                raise ValueError('Incomplete teacher or wrong time origin')
            np.testing.assert_array_equal(f['time'][:], np.arange(21 * 360) + .5)
            wet = f['wet_mask'][:] > 0
            if len(days) * int(wet.sum()) != self.counts[fold]:
                raise ValueError('Wet-mask count differs from finalized index')
            lon, lat = np.meshgrid(f['lon'][:], f['lat'][:], indexing='ij')
            static = [np.sin(np.deg2rad(lon[wet])), np.cos(np.deg2rad(lon[wet])), lat[wet]]
            for day in days:
                x, targets = read_example(f, int(day), wet, static)
                order = np.arange(len(x)) if rng is None else rng.permutation(len(x))
                for start in range(0, len(x), size):
                    ids = order[start:start + size]
                    yield x[ids], targets[ids, 0]


def normalized_batch(x, y, stats, size):
    xm, xs, ym, ys = stats
    n = len(y)
    if n < 1 or n > size or x.shape != (n, len(FEATURES)) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid minibatch')
    xb = np.zeros((size, len(FEATURES)), dtype=np.float32)
    yb = np.zeros(size, dtype=np.float32)
    mask = np.zeros(size, dtype=np.float32)
    xb[:n] = (x - xm) / xs
    yb[:n] = (y - ym) / ys
    mask[:n] = 1
    if not np.isfinite(xb).all() or not np.isfinite(yb).all():
        raise ValueError('Nonfinite normalized minibatch')
    return xb, yb, mask


def evaluate(params, data, batch_size):
    n = 0
    square = bias = absolute = zero = mean = 0.
    for x, y in data.batches('validation', batch_size):
        xb, _, _ = normalized_batch(x, y, data.stats, batch_size)
        p = np.asarray(predict(params, xb), dtype=np.float64)[:len(y)] * data.stats[3] + data.stats[2]
        if not np.isfinite(p).all():
            raise FloatingPointError('Nonfinite validation prediction')
        e = p - y
        n += len(y)
        square += float(e @ e); bias += float(e.sum()); absolute += float(abs(e).sum())
        zero += float(y @ y); mean += float(np.sum((y - data.stats[2]) ** 2))
    if n != data.counts['validation'] or not n:
        raise ValueError('Incomplete validation pass')
    return dict(validation_mse_normalized=square / n / data.stats[3] ** 2,
                validation_rmse_W_m2=np.sqrt(square / n), validation_bias_W_m2=bias / n,
                validation_mae_W_m2=absolute / n, zero_flux_rmse_W_m2=np.sqrt(zero / n),
                mean_flux_rmse_W_m2=np.sqrt(mean / n))


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        host = {**payload, **{key: jax.device_get(payload[key]) for key in ('params', 'optimizer', 'best_params')}}
        pickle.dump(host, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def export(output, state, stats):
    metadata = {**state['settings'], 'target': TARGETS[0], 'features': FEATURES,
                'normalization_scope': 'training years 2003-2016 only', 'epoch': state['epoch']}
    save_model(output / 'last.npz', state['params'], stats, metadata)
    save_model(output / 'best.npz', state['best_params'], stats, {**metadata, 'epoch': state['best_epoch']})
    temporary = output / 'history.tmp.csv'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(state['history'][0]))
        writer.writeheader(); writer.writerows(state['history'])
    temporary.replace(output / 'history.csv')
    report = dict(epoch=state['epoch'], best_epoch=state['best_epoch'],
                  best_validation=state['history'][state['best_epoch']], independent_test_used=False,
                  online_stability_tested=False, resume_granularity='completed epoch')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


def train(dataset, output, epochs=400, batch_size=1024, lr=1e-4, seed=7, width=256, resume=False):
    if epochs < 1 or batch_size < 1 or width < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid training settings')
    data = Dataset(dataset)
    settings = dict(dataset_signature=data.signature, batch_size=batch_size, lr=lr, seed=seed,
                    width=width, architecture=[len(FEATURES), width, width, width, 1], optimizer='Adam')
    output = Path(output)
    optimizer = optax.adam(lr)
    rng = np.random.default_rng(seed)
    if resume:
        # Only load checkpoints produced by this trainer; pickle is not an untrusted exchange format.
        with (output / 'resume.pkl').open('rb') as stream:
            state = pickle.load(stream)
        if state['settings'] != settings:
            raise ValueError('Resume settings or finalized dataset differ')
        if epochs < state['epoch']:
            raise ValueError('Target epoch precedes checkpoint')
        rng.bit_generator.state = state['rng']
    else:
        output.mkdir(parents=True, exist_ok=False)
        params = initialize(seed, width)
        state = dict(settings=settings, epoch=0, params=params, optimizer=optimizer.init(params),
                     rng=rng.bit_generator.state, best_params=params, best_epoch=0, history=[])
        state['history'].append(dict(epoch=0, train_mse_normalized=None, **evaluate(params, data, batch_size)))
        atomic_checkpoint(output / 'resume.pkl', state)
    export(output, state, data.stats)

    @jax.jit
    def update(params, opt_state, x, y, mask):
        def loss(p):
            return jnp.sum(mask * (predict(p, x) - y) ** 2) / mask.sum()
        value, grad = jax.value_and_grad(loss)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, updates)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves((params, opt_state, grad))]))
        return params, opt_state, value, finite

    for epoch in range(state['epoch'] + 1, epochs + 1):
        started = time.monotonic(); total = 0.; count = 0
        for batch, (x, y) in enumerate(data.batches('train', batch_size, rng), 1):
            state['params'], state['optimizer'], loss, finite = update(
                state['params'], state['optimizer'], *normalized_batch(x, y, data.stats, batch_size))
            if not bool(finite) or not np.isfinite(float(loss)):
                raise FloatingPointError(f'Nonfinite update at epoch {epoch} batch {batch}; previous epoch checkpoint retained')
            total += float(loss) * len(y); count += len(y)
            if batch % 1000 == 0:
                print(f'EPOCH {epoch}/{epochs} examples={count}/{data.counts["train"]} elapsed={time.monotonic()-started:.1f}s', flush=True)
        if count != data.counts['train'] or not count:
            raise ValueError('Incomplete training pass')
        row = dict(epoch=epoch, train_mse_normalized=total / count, **evaluate(state['params'], data, batch_size))
        if row['validation_mse_normalized'] < state['history'][state['best_epoch']]['validation_mse_normalized']:
            state['best_params'] = state['params']; state['best_epoch'] = epoch
        state.update(epoch=epoch, rng=rng.bit_generator.state)
        state['history'].append(row)
        atomic_checkpoint(output / 'resume.pkl', state)
        export(output, state, data.stats)
        print(json.dumps({**row, 'best_epoch': state['best_epoch'], 'wall_seconds': time.monotonic()-started}), flush=True)
    return state


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset'); p.add_argument('output')
    p.add_argument('--epochs', type=int, default=400); p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--seed', type=int, default=7)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    train(a.dataset, a.output, a.epochs, a.batch_size, a.lr, a.seed, resume=a.resume)
