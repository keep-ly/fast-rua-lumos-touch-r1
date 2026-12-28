"""Hardware-free verification that shortening execution does not play later steps."""
import unittest
from control_runtime import (
    background_failure_transition,
    chunk_index,
    inference_deadline,
    pop_ordered_ready,
)

class TimingTests(unittest.TestCase):
    def test_out_of_order_expiry_marker_does_not_strand_sequence(self):
        buffer = {
            4: ('result-4',),
            3: ('__expired__', None),
            2: ('result-2',),
            6: ('result-6',),
        }
        expected, ready = pop_ordered_ready(buffer, 2)
        self.assertEqual(expected, 5)
        self.assertEqual([request_id for request_id, _ in ready], [2, 3, 4])
        self.assertEqual(list(buffer), [6])

    def test_inference_failure_transitions_to_powered_hold(self):
        mode, reason = background_failure_transition('inference', ('inference', 'deadline exceeded'))
        self.assertEqual(mode, 'hold')
        self.assertEqual(reason, 'inference: deadline exceeded')

    def test_failure_does_not_change_existing_hold(self):
        mode, reason = background_failure_transition('hold', ('inference', 'deadline exceeded'))
        self.assertEqual(mode, 'hold')
        self.assertIsNone(reason)

    def test_manual_or_optional_deadline(self):
        self.assertEqual(inference_deadline(100),float('inf'))
        self.assertEqual(inference_deadline(100,120),220)
        for invalid in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError): inference_deadline(100,invalid)
    def test_original_timeline(self):
        self.assertEqual(chunk_index(1),30)
        self.assertEqual(chunk_index(4),99)

    def test_ten_steps_and_wait(self):
        for i in range(10):
            self.assertEqual(chunk_index((i+.1)/30,execute_steps=10),i)
        for elapsed in [10/30,.5,1,60]:
            self.assertEqual(chunk_index(elapsed,execute_steps=10),9)

if __name__=='__main__': unittest.main()
