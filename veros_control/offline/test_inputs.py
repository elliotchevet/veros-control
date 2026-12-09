import unittest
from datetime import datetime
from inputs import glorys_timestamp, gap_neighbors, gap_intervals

class Variable:
    def __init__(self, units, value):
        self.attrs={'units':units};self.value=value
    def __getitem__(self, index):return self.value

class InputsTests(unittest.TestCase):
    def test_timestamp_encodings(self):
        self.assertEqual(glorys_timestamp(Variable('hours since 1950-01-01',24)),datetime(1950,1,2))
        self.assertEqual(glorys_timestamp(Variable('days since 2004-01-01',0)),datetime(2004,1,1))
        with self.assertRaises(ValueError):glorys_timestamp(Variable('weeks since 2004-01-01',0))
    def test_approved_interpolation(self):
        self.assertEqual(gap_neighbors(2015,11),((2015,10),(2015,12)))
        with self.assertRaises(FileNotFoundError):gap_neighbors(2015,10)
        self.assertEqual(gap_intervals()[0],(15*360+9*30,15*360+11*30))

if __name__=='__main__':unittest.main()
