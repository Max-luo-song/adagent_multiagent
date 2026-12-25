import unittest

from cc_bank import CASES, NAMES, history, setup
from cc_bank_report import responses


class ConflictTests(unittest.TestCase):
    def test_matched_history(self):
        for kind, layout, event in CASES:
            initial, _, lead = setup(kind, layout, event)
            reference, _, ref_lead = setup(kind, layout, 1-event)
            self.assertEqual(history(initial, lead), history(reference, ref_lead))
            self.assertTrue(any(lead(i/2) != ref_lead(i/2) for i in range(2, 17)))

    def test_censor_contact_and_noise(self):
        def trace(values):
            return [{key: [0, 0, 0, v, 0] for key in NAMES} for v in values]
        ref = trace([5]*5)
        self.assertFalse(responses(ref, trace([5, 5, 4, 6, 5]), 9))
        self.assertFalse(responses(ref, trace([5, 5, 4, 4, 4]), 1.5))
        self.assertEqual(responses(ref, trace([5, 5, 4, 4, 4]), 2)["lead"]["onset"], 1)

    def test_reference_is_in_front_of_followers(self):
        for kind, layout, event in CASES:
            initial, _, _ = setup(kind, layout, event)
            for first, second in (("lead", "rear"), ("third", "fourth")):
                self.assertGreater((initial[first][0]-initial[second][0])*initial[first][3], 0)


if __name__ == "__main__":
    unittest.main()
