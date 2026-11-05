import unittest
from learning_pilot import expression, score, tasks, eligible

class Gates(unittest.TestCase):
    def test_reject_generated_side_effects(self):
        for source in ["__import__('os').system('echo bad')",'(1).__class__','[x for x in range(100)]','2**100000','open("x")']:
            with self.assertRaises(ValueError): expression(source,3)
    def test_signed_rounding(self):
        t=next(t for t in tasks() if t['id']=='ceil')
        self.assertEqual(score('-(-x // 7)',t)[0],1)
        self.assertLess(score('x // 7',t)[0],1)
    def test_no_false_promotions(self):
        self.assertFalse(eligible({'a':1},{'a':1},0))
        self.assertFalse(eligible({'a':.5,'b':1},{'a':1,'b':.9},0))
        self.assertFalse(eligible({'a':.5},{'a':.51},0))
        self.assertTrue(eligible({'a':.5},{'a':.6},0))
    def test_splits(self):
        self.assertEqual(len(set(t['id'] for t in tasks())),6)

if __name__=='__main__':unittest.main()
