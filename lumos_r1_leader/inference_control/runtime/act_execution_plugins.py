"""Adapters: unchanged LeRobot ACT selection; optional causal SciPy filter.

Backends return physical-unit chunks. No robot connections or motor writes here.
"""
from types import SimpleNamespace
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler


class NumpyACTTemporalEnsembler:
    """Allocation-light equivalent of LeRobot ACTTemporalEnsembler.

    The official implementation is retained as the behavioral reference in
    tests.  This version applies the same online weighted-average equations in
    float32 without starting PyTorch tensor kernels on the X5 for every chunk.
    """
    def __init__(self, coefficient, chunk_size):
        self.chunk_size = int(chunk_size)
        # Generate constants once with the official PyTorch operations so the
        # optimized path starts from exactly the same float32 coefficients.
        official_weights = torch.exp(-coefficient * torch.arange(self.chunk_size))
        self.weights = official_weights.numpy()
        self.weights_cumsum = torch.cumsum(official_weights, dim=0).numpy()
        self.reset()

    def reset(self):
        self.actions = None
        self.counts = None

    def update(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.chunk_size, 7):
            raise ValueError(f'Expected [{self.chunk_size},7] actions')
        if self.actions is None:
            self.actions = actions.copy()
            self.counts = np.ones(self.chunk_size, dtype=np.int64)
        else:
            counts = self.counts
            self.actions *= self.weights_cumsum[counts - 1, None]
            self.actions += actions[:-1] * self.weights[counts, None]
            self.actions /= self.weights_cumsum[counts, None]
            self.counts = np.minimum(counts + 1, self.chunk_size)
            self.actions = np.concatenate((self.actions, actions[-1:]), axis=0)
            self.counts = np.concatenate((self.counts, np.ones(1, dtype=np.int64)))
        result = self.actions[0].copy()
        self.actions = self.actions[1:]
        self.counts = self.counts[1:]
        return result


class BackendACTPolicy(ACTPolicy):
    def __init__(self, backend, mode='queue', execute_steps=100, coefficient=.01):
        torch.nn.Module.__init__(self)
        if mode not in ('queue', 'temporal') or not 1 <= execute_steps <= 100:
            raise ValueError('Invalid selection configuration')
        self.backend = backend
        self.config = SimpleNamespace(chunk_size=100,
            n_action_steps=1 if mode == 'temporal' else execute_steps,
            temporal_ensemble_coeff=coefficient if mode == 'temporal' else None)
        if mode == 'temporal':
            self.temporal_ensembler = ACTTemporalEnsembler(coefficient, 100)
        self.reset()  # inherited official reset

    def predict_action_chunk(self, batch):
        chunk = np.asarray(self.backend.infer(batch['images'], batch['state']), dtype=np.float32)
        if chunk.shape != (100, 7) or not np.isfinite(chunk).all():
            raise ValueError('Backend must return finite [100,7] physical-unit actions')
        return torch.from_numpy(chunk[None])


class TrajectoryFilter:
    def __init__(self, mode='none', fps=30, cutoff=5, order=2):
        if mode not in ('none', 'butterworth'):
            raise ValueError('Unknown filter')
        self.mode = mode
        self.zi = None
        if mode == 'butterworth':
            from scipy.signal import butter, sosfilt, sosfilt_zi
            if not 0 < cutoff < fps / 2:
                raise ValueError('Cutoff must be below Nyquist frequency')
            self.sos = butter(order, cutoff, fs=fps, output='sos')
            self.sosfilt, self.sosfilt_zi = sosfilt, sosfilt_zi

    def reset(self, state=None):
        self.zi = None
        if self.mode != 'none' and state is not None:
            self.zi = self.sosfilt_zi(self.sos)[:, :, None] * np.asarray(state)[:6][None, None, :]

    def apply(self, action):
        action = np.asarray(action, dtype=float).copy()
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Invalid action')
        if self.mode == 'none':
            return action
        if self.zi is None:
            self.reset(action)
        filtered, self.zi = self.sosfilt(self.sos, action[None, :6], axis=0, zi=self.zi)
        action[:6] = filtered[0]
        return action  # gripper deliberately unchanged


class PolicyPipeline:
    """Call once per 30 Hz policy tick, never per 50 Hz CAN dispatch."""
    def __init__(self, backend, selection='queue', execute_steps=100,
                 coefficient=.01, filter_mode='none', cutoff=5):
        self.policy = BackendACTPolicy(backend, selection, execute_steps, coefficient)
        self.fast_temporal_ensembler = (
            NumpyACTTemporalEnsembler(coefficient, 100) if selection == 'temporal' else None
        )
        self.filter = TrajectoryFilter(filter_mode, cutoff=cutoff)

    def reset(self, state=None):
        self.policy.reset()
        if self.fast_temporal_ensembler is not None:
            self.fast_temporal_ensembler.reset()
        self.filter.reset(state)

    def step(self, images, state):
        raw = self.policy.select_action({'images': images, 'state': state}).numpy()[0]
        return raw, self.filter.apply(raw)

    def step_from_chunk(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (100, 7) or not np.isfinite(chunk).all():
            raise ValueError('Backend must return finite [100,7] physical-unit actions')
        if self.policy.config.n_action_steps == 1:
            raw = self.fast_temporal_ensembler.update(chunk)
        else:
            raw = chunk[0]
        return raw, self.filter.apply(raw)
