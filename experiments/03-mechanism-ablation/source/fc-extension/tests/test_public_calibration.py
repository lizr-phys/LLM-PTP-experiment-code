"""Short analytic tests, independent of gem5 or pretrained-model execution."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def load_module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis=load_module("analyze_public_calibration")
extractor=load_module("extract_paise_public")


class PublicEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence=json.loads((ROOT/"data/public/paise-2025/evidence.json").read_text())
        cls.config=json.loads((ROOT/"configs/calibration/public_fig15.json").read_text())
        with (ROOT/cls.config["dataset"]).open() as f:
            cls.rows=list(csv.DictReader(f))

    def test_rounding_and_source_unknowns(self):
        checks=analysis.table_checks(self.evidence)
        self.assertEqual(len(checks),9)
        self.assertTrue(all(r["rounding_consistent"] for r in checks))
        self.assertIsNone(self.evidence["fig15"]["batch"])
        self.assertFalse(self.config["runtime_calibration_allowed"])

    def test_marker_geometry_and_regression_exclusion(self):
        # A closed square at N=10,T=20; open straight line is not a measurement.
        text='<svg xmlns="http://www.w3.org/2000/svg"><g id="plot"><path stroke="red" transform="matrix(1,0,0,1,0,0)" d="M 9 19 L 11 19 L 11 21 L 9 21 Z"/><path stroke="red" transform="matrix(1,0,0,1,0,0)" d="M 0 0 L 20 20"/></g></svg>'
        p=dict(panel="test",group="plot",metric="end_to_end_seconds",unit="s",
               x_anchors=[[0,0],[100,100]],y_anchors=[[0,0],[100,100]],bounds=[0,100,0,100])
        evidence={"fig15":{"extraction":dict(panels=[p],colors={"red":"gpu_only"},
            coordinate_tolerance=0.1,snap_grid_tokens=10,max_snap_error_tokens=0.6)}}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"fixture.svg"
            path.write_text(text)
            rows=extractor.extract(path,evidence)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]["output_tokens"],rows[0]["value"]),(10,20))

    def test_held_out_values_do_not_change_coefficients(self):
        first,_=analysis.aggregate_fit(self.rows,self.config)
        rows=copy.deepcopy(self.rows)
        for r in rows:
            if r["panel"]=="15a" and r["mode"]=="gpu_only" and int(r["output_tokens"])%40>=20:
                r["value"]=str(float(r["value"])*2)
        second,_=analysis.aggregate_fit(rows,self.config)
        self.assertEqual(first["coefficients"],second["coefficients"])
        self.assertGreater(second["held_out_rmse_seconds"],first["held_out_rmse_seconds"])
        self.assertFalse(set(first["train_lengths"])&set(first["held_out_lengths"]))

    def test_equal_total_does_not_identify_memory_cost(self):
        result=analysis.identifiability(self.evidence)
        self.assertEqual((result["rank"],result["nullity"]),(1,2))
        fixed=np.array([60.,0.,0.])
        memory=np.array([0.,60.,0.])
        observation=np.array(result["design_matrix"])
        np.testing.assert_array_equal(observation@fixed,observation@memory)
        self.assertEqual(float(np.array([1.,2.,1.])@fixed),60)
        self.assertEqual(float(np.array([1.,2.,1.])@memory),120)
        row=next(r for r in result["scenarios"] if r["model"]=="llama2_7b" and r["operator"]=="AS")
        self.assertEqual((row["reported_sum_us"],row["memory_dominated_half_bandwidth_sum_us"]),(152,212))

    def test_independent_panels_support_percent_definition(self):
        result=analysis.cross_panel_check(self.rows)
        self.assertGreater(result["pairs_checked"],100)
        self.assertLess(result["max_latency_reduction_discrepancy_percentage_points"],0.1)
        peak=result["largest_digitized_marker"]
        self.assertEqual((peak["mode"],peak["output_tokens"]),("as_only",80))
        self.assertAlmostEqual(peak["percent"],48.3,delta=0.2)
        self.assertFalse(result["used_for_fit"])


if __name__=="__main__":
    unittest.main()
