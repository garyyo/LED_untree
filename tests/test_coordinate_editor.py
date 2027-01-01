import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from coordinate_editor import digest, read_points, save_coordinates

class SaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for folder in ('lights','web'):
            (self.root/folder).mkdir()
            (self.root/folder/'final_coords.csv').write_text('light_index,x,y,z\n0,0,0,0\n1,1,2,3\n2,2,4,6\n')
        self.revision=digest(self.root)
    def test_save_updates_both_and_keeps_original_backups(self):
        points=read_points(self.root);points[1]['x']=42
        backup,revision=save_coordinates(self.root,points,self.revision)
        self.assertNotEqual(revision,self.revision)
        self.assertEqual(read_points(self.root)[1]['x'],42)
        self.assertEqual((self.root/'lights/final_coords.csv').read_bytes(),(self.root/'web/final_coords.csv').read_bytes())
        self.assertIn('1,1,2,3',(self.root/backup/'lights-final_coords.csv').read_text())
    def test_external_change_blocks_overwrite(self):
        points=read_points(self.root)
        with (self.root/'web/final_coords.csv').open('a') as stream: stream.write('\n')
        with self.assertRaisesRegex(ValueError,'changed outside'):
            save_coordinates(self.root,points,self.revision)
    def test_duplicate_identity_rejected(self):
        points=read_points(self.root);points[1]['light_index']=0
        with self.assertRaisesRegex(ValueError,'identities'):
            save_coordinates(self.root,points,self.revision)
    def test_nonfinite_coordinate_rejected(self):
        points=read_points(self.root);points[0]['x']=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            save_coordinates(self.root,points,self.revision)
    def test_second_file_failure_rolls_back_first(self):
        import os
        original=os.replace
        def replace(src,dst):
            if Path(dst).parent.name=='web': raise OSError('simulated save failure')
            return original(src,dst)
        points=read_points(self.root);points[1]['x']=99
        with patch('coordinate_editor.os.replace',side_effect=replace),self.assertRaises(OSError):
            save_coordinates(self.root,points,self.revision)
        self.assertEqual(digest(self.root),self.revision)
