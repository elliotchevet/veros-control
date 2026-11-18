"""Temporal weighting and gradient boundaries; neither changes the forward state."""
import jax


def validate_temporal_loss(weighting, truncate_steps, iterations, sample_steps):
    if weighting not in ('uniform', 'linear'):
        raise ValueError('Temporal loss weighting must be uniform or linear')
    if not isinstance(truncate_steps, int) or truncate_steps < 0:
        raise ValueError('Truncation interval must be a nonnegative integer')
    if sample_steps <= 0 or iterations < sample_steps:
        raise ValueError('Temporal loss requires at least one sampled step')


def sample_weight(step, iterations, sample_steps, weighting):
    # Mean-one weights preserve the existing mean/sum reduction scale.
    if weighting == 'uniform':
        return 1.
    return 2. * (step / sample_steps) / (iterations // sample_steps + 1)


def truncate_carry(carry, step, interval):
    if not interval:
        return carry
    return jax.lax.cond(step % interval == 0,
                        lambda x: jax.tree_util.tree_map(jax.lax.stop_gradient, x),
                        lambda x: x, carry)


def check_temporal_checkpoint(checkpoint, config):
    for key, default in (('temporal_loss_weighting', 'uniform'), ('truncate_bptt_steps', 0)):
        if checkpoint.get(key, default) != getattr(config, key, default):
            raise ValueError(f'Checkpoint {key} differs; start a fresh objective')
