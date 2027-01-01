from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_coordinates import check

class NeighborCheckTests(unittest.TestCase):
    def test_straight_string_and_endpoints(self):
        rows=check({0:(0,0,0),1:(1,0,0),2:(2,0,0)},0)
        self.assertEqual([r['status'] for r in rows],['endpoint','pass','endpoint'])
    def test_displaced_middle_fails(self):
        rows=check({0:(0,0,0),1:(1,2,0),2:(2,0,0)},.1)
        self.assertEqual(rows[1]['status'],'fail')
        self.assertAlmostEqual(rows[1]['excess'],.9)
    def test_boundary_failure_is_retained_but_separated(self):
        rows=check({99:(0,0,0),100:(1,2,0),101:(2,0,0)},.1,[(90,110)])
        self.assertEqual(rows[1]['status'],'boundary-fail')
    def test_tolerance_is_added_to_radius(self):
        rows=check({0:(0,0,0),1:(1,2,0),2:(2,0,0)},1)
        self.assertEqual(rows[1]['status'],'pass')
    def test_gaps_are_not_connected(self):
        rows=check({0:(0,0,0),2:(1,0,0),3:(2,0,0)},0)
        self.assertEqual(rows[1]['status'],'missing-neighbor')
    def test_identical_neighbors_are_supported(self):
        rows=check({0:(0,0,0),1:(0,1,0),2:(0,0,0)},.1)
        self.assertEqual(rows[1]['status'],'fail')
