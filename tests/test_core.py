import unittest
from core import value, reward, move_from_text, ILLEGAL_SCORE

class TestReward(unittest.TestCase):
    def test_cp(self): self.assertEqual(value({'cp':-650,'mate':None}),-650)
    def test_mate(self):
        self.assertEqual(value({'cp':9997,'mate':3}),31997)
        self.assertEqual(value({'cp':-9997,'mate':-3}),-31997)
    def test_illegal(self):
        r={'raw_scores':{'e2e4':42}}
        self.assertEqual(reward(r,'FINAL_ANSWER: e2e4'),42)
        self.assertEqual(reward(r,'FINAL_ANSWER: e2e5'),ILLEGAL_SCORE)
        self.assertEqual(reward(r,'reason\nFINAL_ANSWER: e2e4'),ILLEGAL_SCORE)
        self.assertEqual(reward(r,'FINAL_ANSWER: e2e4\nextra'),ILLEGAL_SCORE)
    def test_chat(self): self.assertEqual(move_from_text([{'content':'FINAL_ANSWER: a7a8q'}]),'a7a8q')
    def test_bounds(self):
        with self.assertRaises(ValueError): value({'cp':-40000,'mate':None})
        with self.assertRaises(ValueError): value({'cp':0,'mate':0})

if __name__=='__main__': unittest.main()
