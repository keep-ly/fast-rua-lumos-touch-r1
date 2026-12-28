import unittest
import numpy as np
import torch
from act_execution_plugins import BackendACTPolicy, PolicyPipeline, TrajectoryFilter
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler


class Backend:
    def __init__(self): self.calls = 0
    def infer(self, images, state):
        self.calls += 1
        return np.repeat((np.arange(100) + 100 * self.calls)[:, None], 7, axis=1).astype('float32')


class Tests(unittest.TestCase):
    def test_official_methods_and_queue(self):
        self.assertIs(BackendACTPolicy.select_action, ACTPolicy.select_action)
        self.assertIs(BackendACTPolicy.reset, ACTPolicy.reset)
        backend = Backend(); pipeline = PolicyPipeline(backend, execute_steps=3)
        values = [pipeline.step(None, None)[0][0] for _ in range(5)]
        self.assertEqual(values, [100, 101, 102, 200, 201])
        self.assertEqual(backend.calls, 2)
        pipeline.reset(); self.assertEqual(pipeline.step(None, None)[0][0], 300)

    def test_temporal_matches_official(self):
        backend = Backend(); pipeline = PolicyPipeline(backend, selection='temporal')
        expected = ACTTemporalEnsembler(.01, 100)
        for i in range(1, 110):
            chunk = np.repeat((np.arange(100) + 100*i)[:, None], 7, axis=1).astype('float32')
            reference = expected.update(torch.from_numpy(chunk[None])).numpy()[0]
            np.testing.assert_allclose(pipeline.step(None, None)[0], reference)

    def test_temporal_chunk_entry_matches_official_update(self):
        backend = Backend(); pipeline = PolicyPipeline(backend, selection='temporal')
        expected = ACTTemporalEnsembler(.01, 100)
        for i in range(1, 10):
            chunk = np.repeat((np.arange(100) + 100*i)[:, None], 7, axis=1).astype('float32')
            reference = expected.update(torch.from_numpy(chunk[None])).numpy()[0]
            np.testing.assert_allclose(pipeline.step_from_chunk(chunk)[0], reference)

    def test_numpy_temporal_matches_official_for_random_chunks(self):
        rng = np.random.default_rng(42)
        pipeline = PolicyPipeline(Backend(), selection='temporal', coefficient=.01)
        expected = ACTTemporalEnsembler(.01, 100)
        for _ in range(250):
            chunk = rng.normal(size=(100, 7)).astype('float32')
            reference = expected.update(torch.from_numpy(chunk[None])).numpy()[0]
            actual = pipeline.step_from_chunk(chunk)[0]
            np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)

    def test_filters(self):
        state = np.arange(7, dtype=float)
        np.testing.assert_array_equal(TrajectoryFilter().apply(state), state)
        f = TrajectoryFilter('butterworth'); f.reset(state)
        np.testing.assert_allclose(f.apply(state), state, atol=1e-10)
        target = state + 1
        result = f.apply(target)
        self.assertTrue(np.all(result[:6] > state[:6]))
        self.assertTrue(np.all(result[:6] < target[:6]))
        self.assertEqual(result[6], target[6])


if __name__ == '__main__': unittest.main()
