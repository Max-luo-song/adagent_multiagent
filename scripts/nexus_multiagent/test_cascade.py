"""Regression checks on the real seed-zero paired recordings."""
import unittest
from cascade_check import root, measure, json, arms, interp, np

class CascadeTest(unittest.TestCase):
    def setUp(self):
        self.d=json.loads((root/'0_16_3.4.json').read_text())

    def test_reference(self):
        self.assertTrue(measure(self.d)['pass_chain'])

    def test_no_relay(self):
        for o,p in zip(self.d['transfer']['frames'],self.d['hold']['frames']):
            o['C']=p['C']
        self.assertFalse(measure(self.d)['pass_chain'])

    def test_simultaneous(self):
        self.d['brake']['frames'][7]['C'][0]+=2
        r=measure(self.d)
        self.assertEqual(r['C_sec'], r['B_sec'])
        self.assertFalse(r['pass_chain'])

    def test_wrong_replay(self):
        self.d['transfer']['frames'][8]['B'][0]+=1
        with self.assertRaises(AssertionError):
            measure(self.d)

    def test_contact(self):
        f=self.d['brake']['frames'][-1]
        f['C']=f['B']
        r=measure(self.d)
        self.assertTrue(r['contacts'])
        self.assertFalse(r['pass_chain'])

    def test_wrap(self):
        z=np.array([[0,0,np.pi-.1],[0,0,-np.pi+.1]])
        self.assertAlmostEqual(interp(z,.25)[2],np.pi)
