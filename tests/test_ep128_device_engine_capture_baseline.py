"""Direct capture HC/U coordinates equal the established raw-capture pipeline."""

from pathlib import Path
import tempfile
import unittest

import ep128_device_engine_capture as direct
import profile_ep128 as core
from tools.u_swimlane_probe import round_coordinates
from test_ep128_device_engine_capture import fixture


class CaptureBaselineTests(unittest.TestCase):
    def test_raw_csv_hc_and_u_coordinates_are_identical_without_any_old_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            item,config,manifest,kernel,_=fixture(Path(temporary))
            declared=core.normalize_case(config["defaults"],item,manifest.parent,
                                         capture_purpose="host_stack_diagnostic")
            model=core.referenced_object(config["sample_model"],manifest.parent,"sample_model")
            core.validate_models(model,None)
            capture=core.read_capture(kernel,"dp4")
            measured=core.measure_capture(capture,model,{**declared,"trim_rounds":0},manifest.parent)
            expected,anchors=round_coordinates(measured,capture,{**declared,"trim_rounds":0})
            actual=direct.analyze_capture_case(item,config,manifest.parent,"dp4",expected_bs=2,expected_s=7,
                                               progress=lambda _:None)
            self.assertEqual(actual["status"],"READY",actual.get("error"))
            self.assertEqual(actual["export_version"],"20261130.3.direct_captures")
            self.assertEqual(actual["declaration_validation"]["status"],"EXPECTED_DECLARATION_MATCHED")
            self.assertEqual(actual["actual_bs_status"],"NOT_EXPORTED")
            self.assertEqual(actual["device_anchors"],anchors)
            fields=("round_id","start_ns","end_ns","origin_ns","duration_ns","u_ns","regions","u_windows","stage_status")
            self.assertEqual([{key:row[key] for key in fields} for row in actual["rounds"]],expected)
            for row in actual["rounds"]:
                stages=[stage for window in row["u_windows"] for stage in window["stages"]]
                self.assertEqual([stage["stage_number"] for stage in stages],list(range(1,16)))
                self.assertEqual(sum(int(stage["end_ns"])-int(stage["start_ns"]) for stage in stages),row["u_ns"])
                self.assertEqual(sum(region["duration_ns"] for region in row["regions"].values())+row["u_ns"],row["duration_ns"])
            self.assertEqual(actual["device_task_links"]["source_reuse"]["status"],"DIRECT_CAPTURE_NOT_REQUESTED")
            self.assertFalse(actual["device_task_links"]["links"] or actual["device_task_links"]["task_edges"])


if __name__=="__main__":
    unittest.main()
