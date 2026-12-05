# -*- coding: utf-8 -*-
import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_trace import export_token,dgrid,quality_controls,sha,INPUT_HASHES,read_xlsx_ooxml
class TestAudit(unittest.TestCase):
 def test_decimal_grid(self):
  self.assertTrue(dgrid('1.20',2));self.assertFalse(dgrid('1.201',2))
 def test_export_serializer(self):
  self.assertEqual(export_token(123.0),'123.0');self.assertEqual(export_token(1.23456789012345678),'1.23456789012346')
 def test_excel_controls(self):
  x=quality_controls(20261118+200)
  self.assertTrue(x['all_controls_passed'],str(x))
 def test_original_hashes_if_present(self):
  inp=Path(__file__).resolve().parents[1]/'input'
  if not inp.exists():self.skipTest('внешние входные XLSX не приложены в пакет')
  for name,hashsum in INPUT_HASHES.items():
   if not (inp/name).exists():continue
   self.assertEqual(sha(inp/name),hashsum)
   arr,heads,cells,metadata=read_xlsx_ooxml(inp/name)
   self.assertTrue(np.array_equal(arr[:,0],np.arange(len(arr))))
if __name__=='__main__':unittest.main()
