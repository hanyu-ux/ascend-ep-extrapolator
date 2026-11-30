"""Existing-capture orchestration never samples or invents missing RPC cost."""

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import profile_ep128 as core
import ep128_worker_rpc_probe as probe
from test_ep128_device_engine_capture import fixture


def job(values):
    item, config, manifest, kernel, trace = values
    case = core.normalize_case(config['defaults'], item, manifest.parent, capture_purpose='host_stack_diagnostic')
    return {'rank':'dp4', 'case_name':'bs2-s7', 'kernel_path':str(kernel), 'trace_path':str(trace),
            'case':case, 'model':config['sample_model'], 'base':str(manifest.parent)}


def append_rpc(values):
    submitted=job(values)
    capture=core.read_capture(values[3],'dp4')
    measured=core.measure_capture(capture, submitted['model'], {**submitted['case'],'trim_rounds':0}, Path(submitted['base']))
    cycle=measured['rounds'][0]
    a,b=int(cycle['start_ns']),int(cycle['end_ns'])
    def event(name,left,right,pyid,parent):
        return {'ph':'X','cat':'python_function','name':name,'pid':75,'tid':75,
                'ts':str(Decimal(left-423)/1000),'dur':str(Decimal(right-left)/1000),
                'args':{'Python id':pyid,'Python parent id':parent}}
    events=json.loads(values[4].read_text(encoding='utf-8'))
    events += [event('vllm/v1/executor/multiproc_executor.py(500): worker_busy_loop',a-100,b+1000,1,None),
               event('vllm/distributed/device_communicators/shm_broadcast.py(400): dequeue',a+1,b-2,2,1),
               event('<built-in method poll of zmq.backend.Socket object>',a+2,b-3,3,2),
               event('vllm/v1/worker/gpu/model_runner.py(1600): execute_model',b-1,b+500,4,1)]
    values[4].write_text(json.dumps(events),encoding='utf-8')
    return b-a-5


class WorkerRPCProbeTests(unittest.TestCase):
    def test_real_reader_path_uses_two_stream_passes_and_no_sampling_or_source_resolver(self):
        from ep128_worker_rpc_trace import scan_trace
        with tempfile.TemporaryDirectory(prefix='内网 RPC ') as td:
            values=fixture(Path(td)/'dp4')
            expected_wait=append_rpc(values)
            original={p:p.read_bytes() for p in values[2:]}
            with patch.object(core,'residual_host_rows',side_effect=AssertionError('No expensive source resolver')), \
                 patch.object(subprocess,'Popen',side_effect=AssertionError('No new sample')), \
                 patch.object(core,'residual_iter_trace_events',wraps=core.residual_iter_trace_events) as scans, \
                 patch('ep128_worker_rpc_trace.scan_trace',wraps=scan_trace) as target:
                result=probe.analyze_capture(job(values),progress=lambda _:None)
            self.assertEqual(result['status'],'RPC_WAIT_EVIDENCE',result.get('error'))
            self.assertEqual(result['clock_status'],'ALIGNED_X_EVENTS')
            self.assertEqual((scans.call_count,target.call_count,result['trace_passes']),(2,1,2))
            self.assertEqual(result['summary']['rpc_wait_wall_ns'],expected_wait)
            wait=result['rpc_waits'][0]
            self.assertEqual(wait['measured_wall_ns'],expected_wait)
            self.assertEqual(wait['device_execution_covered_ns']+wait['not_covered_by_recorded_execution_ns'],expected_wait)
            self.assertFalse(result['clock_evidence']['cross_rank_clock_verified'])
            self.assertFalse(result['sampling_started'])
            for path,raw in original.items():self.assertEqual(path.read_bytes(),raw)

    def test_missing_rpc_is_unavailable_not_zero_and_keeps_hc_device_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            result=probe.analyze_capture(job(fixture(Path(td)/'dp4')),progress=lambda _:None)
            self.assertEqual(result['status'],'NO_RPC_EVIDENCE',result.get('error'))
            self.assertIsNone(result['summary']['rpc_wait_wall_ns'])
            self.assertTrue(result['rounds'])
            self.assertGreater(result['device_coverage']['compute_union_ns'],0)
            self.assertEqual(result['hc_status'],'MATCHED')

    def test_clock_mismatch_preserves_rpc_wall_but_no_device_intersection_claim(self):
        with tempfile.TemporaryDirectory() as td:
            values=fixture(Path(td)/'dp4');expected=append_rpc(values)
            clock={'status':'CLOCK_MISMATCH','sha256':core.a_sha(values[4]),'clock_offset_ns':'423'}
            with patch.object(core,'residual_trace_scan',return_value=(clock,None)):
                result=probe.analyze_capture(job(values),progress=lambda _:None)
            self.assertEqual(result['status'],'RPC_WAIT_EVIDENCE',result.get('error'))
            self.assertEqual(result['clock_status'],'CLOCK_MISMATCH')
            self.assertEqual(result['summary']['rpc_wait_wall_ns'],expected)
            self.assertIsNone(result['rpc_waits'][0]['device_execution_covered_ns'])
            self.assertIsNone(result['rpc_waits'][0]['outside_hc_ns'])

    def test_wrong_declaration_or_rank_cannot_borrow_another_capture(self):
        with tempfile.TemporaryDirectory() as td:
            values=fixture(Path(td)/'dp5',rank='dp4');submitted=job(values)
            with patch.object(core,'read_capture',side_effect=AssertionError('Must validate before read')):
                result=probe.analyze_capture(submitted,progress=lambda _:None)
            self.assertEqual(result['status'],'ERROR');self.assertIn('dp5',result['error'])
            submitted['case']['bs']=8
            result=probe.analyze_capture(submitted,progress=lambda _:None)
            self.assertEqual(result['status'],'ERROR');self.assertIn('BS2-S7',result['error'])

    def test_csv_engine_filter_excludes_control_unknown_and_conflicting_types(self):
        from types import SimpleNamespace
        def task(index,kind,pmu=None):
            return SimpleNamespace(row_index=index,device_id='4',task_type=kind,pmu=pmu or {},start_ns=index*10,end_ns=index*10+5)
        capture={'tasks':[task(1,'AI_CORE'),task(2,'AI_CPU'),task(3,'EVENT_WAIT_SQE'),
                          task(4,'UNKNOWN'),task(5,'AI_CORE',{'core_type':'AI_CPU'}),task(6,'MEMCPY')]}
        intervals,metadata=probe.csv_execution(capture)
        self.assertEqual(intervals,[(10,15),(20,25),(60,65)])
        self.assertEqual(metadata['classification_counts']['CONFLICT'],1)
        self.assertEqual(metadata['compute_union_ns'],10)
        self.assertEqual(metadata['dma_union_ns'],5)
        capture['tasks'][1].device_id='5'
        with self.assertRaisesRegex(ValueError,'one physical device'):
            probe.csv_execution(capture)

    def test_clock_inventory_is_not_itself_cross_rank_verification(self):
        clock={'status':'ALIGNED_X_EVENTS','clock_offset_ns':'423'}
        evidence=probe._clock_evidence({'clock_evidence':[{'event_index':4,'name':'process_name',
                    'args':{'clockdomain':'same-epoch','crossrankclockverified':True}}]},clock)
        self.assertFalse(evidence['cross_rank_clock_verified'])
        self.assertEqual(len(evidence['recorded_clock_evidence']),1)

    def test_only_complete_explicit_calibration_transforms_the_local_axis(self):
        args={'clockdomain':'common-test','clockcalibrationid':'sample-calibration',
              'clocksource':'recorded-test-bridge','clocktimestampaxis':'trace_ns',
              'crossrankclockverified':True,'crossrankclockoffsetns':'500','crossrankclockuncertaintyns':'7'}
        record={'event_index':9,'name':'rpc.clock_calibration','args':args}
        clock={'status':'ALIGNED_X_EVENTS','clock_offset_ns':'423'}
        result=probe._clock_evidence({'clock_evidence':[record]},clock)
        self.assertTrue(result['cross_rank_clock_verified'])
        self.assertEqual(result['timestamp_to_common_offset_ns'],77)
        self.assertEqual(result['uncertainty_ns'],7)
        other=deepcopy(record);other['event_index']=10;other['args']['crossrankclockoffsetns']='600'
        self.assertFalse(probe._clock_evidence({'clock_evidence':[record,other]},clock)['cross_rank_clock_verified'])


if __name__=='__main__':unittest.main()
