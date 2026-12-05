# -*- coding: utf-8 -*-
import csv, unittest, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_trace import read_xlsx_ooxml
from run_physical import make_rules
class TestPhysical(unittest.TestCase):
 def get(self):
  root=Path(__file__).resolve().parents[1]/'input'
  if not all((root/f).exists() for f in ['X_bp.xlsx','X_nup.xlsx']):self.skipTest('Нужны внешние исходные XLSX')
  n,nh,_,_=read_xlsx_ooxml(root/'X_nup.xlsx');b,bh,_,_=read_xlsx_ooxml(root/'X_bp.xlsx')
  return n,b,{x['id']:x for x in make_rules(n,b,nh,bh)}
 def test_orlov_rectangle_count(self):
  n,b,r=self.get();f=r['PHY03']['flag']
  self.assertEqual(int(np.sum(f[:40])),1)
  self.assertEqual(int(np.sum(f[40:])),470)
  self.assertEqual(int(np.sum(f[40:540])),311)
  self.assertEqual(int(np.sum(f[540:])),159)
 def test_zero_and_mismatch(self):
  n,b,r=self.get()
  self.assertEqual(np.flatnonzero(r['PHY10']['flag']).tolist(),[19]);self.assertEqual(int(np.sum(r['PHY09']['flag'])),0)
 def test_hardener_gt_100(self):
  n,b,r=self.get();f=r['PHY17']['flag']
  self.assertEqual(int(np.sum(f)),674);self.assertEqual(int(np.sum(f[:23])),20);self.assertEqual(int(np.sum(f[23:])),654)
 def test_no_overclaim_as_certified_violation(self):
  n,b,r=self.get();self.assertTrue(all(x['proof_level'] not in ('подтвержденное_нарушение',) for x in r.values()))
if __name__=='__main__':unittest.main()
