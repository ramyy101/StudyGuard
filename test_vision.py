import unittest
import numpy as np
from vision import Gate,identify,eye_offset,contains

class Signals(unittest.TestCase):
    def test_reject_unknown_and_ambiguous(self):
        v=np.array([1.,0])
        self.assertIsNone(identify(v,{}))
        self.assertIsNone(identify(v,{'s':np.array([0,1])}))
        self.assertIsNone(identify(v,{'s':v,'t':v}))
        self.assertEqual(identify(v,{'s':v}),'s')

    def test_duration_and_cooldown(self):
        g=Gate()
        self.assertEqual(g.step({'a'},0),[])
        self.assertEqual(g.step({'a'},1.5),['a'])
        self.assertEqual(g.step({'a'},2),[])
        g.step(set(),3)
        self.assertEqual(g.step({'a'},16),[])
        self.assertEqual(g.step({'a'},18),['a'])

    def test_gap(self):
        g=Gate()
        g.step({'a'},0)
        self.assertEqual(g.step({'a'},5),[])

    def test_cropped_eyes(self):
        self.assertIsNone(eye_offset(np.zeros((50,50,3),np.uint8),np.array([[1,1],[43,1]])))
        self.assertFalse(contains([0,0,30,30],(35,10)))
        self.assertTrue(contains([0,0,30,30],(15,10)))
