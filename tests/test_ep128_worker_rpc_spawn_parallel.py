"""Real subprocess/spawn execution with Unicode Windows-compatible paths."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_ep128_device_engine_capture import fixture
from test_ep128_worker_rpc_probe import append_rpc


ROOT=Path(__file__).resolve().parents[1]
TOOL=ROOT/'tools/u_worker_rpc_probe.py'


class WorkerRPCSpawnTests(unittest.TestCase):
    def test_serial_and_actual_spawn_keep_both_ranks_and_identical_evidence(self):
        with tempfile.TemporaryDirectory(prefix='内网 RPC 并行 ') as td:
            base=Path(td)
            first=fixture(base/'dp0',rank='dp0');second=fixture(base/'dp4',rank='dp4')
            expected=append_rpc(first);self.assertEqual(append_rpc(second),expected)
            config=first[1]
            config['defaults'].update(expected_ranks=2,expected_rank_names=['dp0','dp4'])
            config['cases'][0]['inputs'] += second[0]['inputs']
            manifest=base/'cases.json';manifest.write_text(json.dumps(config),encoding='utf-8')
            summaries=[]
            for workers,name in [(1,'serial'),(2,'spawn')]:
                out=base/name
                result=subprocess.run([sys.executable,'-X','utf8','-B','-S',str(TOOL),str(manifest),
                                       '--workers',str(workers),'--out',str(out)],
                                      cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=60)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                report=json.loads((out/'u_worker_rpc_report.json').read_text(encoding='utf-8'))
                self.assertTrue(report['rank_coverage']['complete'])
                self.assertEqual(report['execution']['workers'],workers)
                summaries.append(report['rank_summary'])
                self.assertEqual({r['rank'] for r in report['rank_summary']},{'dp0','dp4'})
                self.assertNotIn('u_worker_rpc_share_v1',result.stdout)
                self.assertLessEqual((out/'u_worker_rpc_share.json').stat().st_size,40960)
                for rank in ('dp0','dp4'):
                    evidence=json.loads((out/'ranks'/(rank+'.json')).read_text(encoding='utf-8'))
                    self.assertEqual(evidence['summary']['rpc_wait_wall_ns'],expected)
                    self.assertEqual(evidence['trace_passes'],2)
                    self.assertEqual(evidence['status'],'RPC_WAIT_EVIDENCE')
            self.assertEqual(summaries[0],summaries[1])


if __name__=='__main__':unittest.main()
