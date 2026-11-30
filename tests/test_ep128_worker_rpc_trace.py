"""Recorded Worker IPC evidence is distinct from CANN queues and generic waits."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import profile_ep128 as core
import ep128_worker_rpc_trace as rpc


def event(name, start=0, duration=10, *, pid=100, tid=100, pyid=None, parent=None, args=None, cat="python_function", **extra):
    native = dict(args or {})
    if pyid is not None: native["Python id"] = pyid
    if parent is not None: native["Python parent id"] = parent
    return {"ph":"X", "name":name, "cat":cat, "pid":pid, "tid":tid,
            "ts":start, "dur":duration, "args":native, **extra}


class WorkerRPCTraceTests(unittest.TestCase):
    def scan(self, events, *, offset=0):
        with tempfile.TemporaryDirectory(prefix="RPC 内网 ") as temporary:
            path=Path(temporary)/"trace_view.json"
            raw=json.dumps({"traceEvents":events},ensure_ascii=False,separators=(",",":")).encode("utf-8")
            path.write_bytes(raw)
            iterator=core.residual_iter_trace_events
            calls=[]
            def once(*args, **kwargs):
                calls.append(args[0])
                yield from iterator(*args,**kwargs)
            with patch.object(core,"residual_iter_trace_events",side_effect=once):
                result=rpc.scan_trace(core,path,offset,hashlib.sha256(raw).hexdigest())
            self.assertEqual(len(calls),1)
            self.assertEqual(path.read_bytes(),raw)
            return result

    def test_known_worker_RPC_queue_chain_crosses_unemitted_wrapper_without_time_guess(self):
        values=[
            event("vllm/v1/executor/multiproc_executor.py(900): worker_busy_loop",0,10000,pyid=1),
            event("vllm/distributed/device_communicators/shm_broadcast.py(400): dequeue",100,3000,pyid=2,parent=1),
            event("contextlib.py(100): __enter__",110,2900,pyid=3,parent=2),
            event("<built-in method wait of test.Semaphore object>",200,2500,pyid=4,parent=3),
            event("vllm/v1/worker/gpu/model_runner.py(1630): execute_model",4000,5000,pyid=5,parent=1),
        ]
        result=self.scan(values,offset=123)
        by_id={e["event_index"]:e for e in result["events"]}
        self.assertNotIn(3,by_id)
        wait=by_id[4]
        self.assertEqual(wait["start_ns"],200000+123)
        self.assertEqual(wait["end_ns"],2700000+123)
        self.assertEqual(wait["ancestor_event_indexes"],[3,2,1])
        self.assertEqual(wait["ancestor_kinds"],["rpc_dequeue","worker_loop"])
        self.assertEqual(wait["parent_chain_status"],"PYTHON_PARENT_CHAIN_VERIFIED")
        self.assertFalse(wait["rpc_wait_confirmed"])
        self.assertEqual(by_id[2]["proof"],"SOURCE_RPC_DEQUEUE_SCOPE")
        self.assertFalse(by_id[2]["rpc_wait_confirmed"])
        self.assertEqual(by_id[5]["swimlane_kind"],"core_execute")

    def test_CANN_queue_and_DP_wait_are_not_marked_as_RPC_wait(self):
        values=[event("Enqueue@aclnnMatmul"),event("Dequeue@aclnnMatmul"),
                event("vllm/v1/worker/gpu/dp_utils.py(44): sync_cudagraph_and_dp_padding",0,100,pyid=1),
                event("<built-in method wait of process.Work object>",10,50,pyid=2,parent=1),
                event("torch_npu/npu/streams.py(22): wait_event",0,10)]
        result=self.scan(values)
        self.assertEqual([e["kind"] for e in result["events"]],['stream_dependency','dp_sync','cpu_wait'])
        self.assertEqual(result['coverage']['rpc_scope_status'],'NOT_RECORDED')
        self.assertTrue(result['coverage']['absence_is_not_zero_wait'])
        wait=next(e for e in result['events'] if e['kind']=='cpu_wait')
        self.assertEqual(wait['ancestor_kinds'],['dp_sync'])
        self.assertFalse(wait['rpc_wait_confirmed'])

    def test_explicit_wait_and_dequeue_are_different_and_native_Batch_ID_is_not_logical(self):
        values=[event('rpc.broadcast.dequeue batch_id=7',0,10,cat='user_annotation'),
                event('named marker',20,0,cat='user_annotation',args={
                    'stage':'rpc.wait','logical_batch_id':'logical-9','rpc_id':'rpc-7','Batch ID':'0','host':'node-0'}),
                event('stage=rpc.dequeue rpc_id=3',30,5,cat='user_annotation')]
        result=self.scan(values)
        self.assertEqual([e['kind'] for e in result['events']],['rpc_dequeue','rpc_wait','rpc_dequeue'])
        explicit=result['events'][1]
        self.assertTrue(explicit['rpc_wait_confirmed'])
        self.assertEqual(explicit['duration_ns'],0)
        self.assertEqual(explicit['args']['batchid'],'0')
        self.assertNotIn('batchid',explicit['logical_ids'])
        self.assertEqual(explicit['logical_ids']['logicalbatchid'],'logical-9')
        self.assertEqual(explicit['logical_ids']['rpcid'],'rpc-7')
        self.assertEqual(explicit['native_args']['Batch ID'],'0')

    def test_late_device_metadata_rejects_device_RPC_named_task(self):
        values=[event('rpc.wait',0,10,pid=9,cat='user_annotation'),
                event('rpc.wait',0,10,pid=10,cat='kernel'),
                event('rpc.wait',0,10,pid=11,cat='user_annotation'),
                {'ph':'M','name':'process_name','pid':9,'args':{'name':'Ascend Hardware'}},
                {'ph':'M','name':'process_name','pid':11,'args':{'name':'NPUWorker'}}]
        result=self.scan(values)
        self.assertEqual(len(result['events']),1)
        self.assertEqual(result['events'][0]['process_name'],'NPUWorker')
        self.assertEqual(result['counts']['device_events_rejected'],2)

    def test_begin_end_pairs_nest_same_lane_and_keep_original_boundaries(self):
        values=[
            {'ph':'B','name':'worker parent','pid':1,'tid':1,'ts':0,'cat':'user_annotation'},
            {'ph':'B','name':'rpc.wait','pid':1,'tid':1,'ts':10,'cat':'user_annotation'},
            {'ph':'E','pid':1,'tid':1,'ts':40},
            {'ph':'E','pid':1,'tid':1,'ts':50},
        ]
        result=self.scan(values)
        row,=result['events']
        self.assertEqual((row['event_index'],row['end_event_index'],row['ph']),(2,3,'BE'))
        self.assertEqual((row['start_ns'],row['end_ns']),(10000,40000))
        self.assertEqual(row['ancestor_event_indexes'],[1])
        self.assertEqual(row['parent_chain_status'],'BEGIN_END_STACK_VERIFIED')

    def test_broken_B_E_and_negative_durations_are_reported_not_fabricated(self):
        values=[{'ph':'E','pid':1,'tid':1,'ts':10},
                {'ph':'B','name':'rpc.wait','pid':1,'tid':1,'ts':10},
                {'ph':'E','name':'different','pid':1,'tid':1,'ts':20},
                {'ph':'B','name':'rpc.wait','pid':1,'tid':1,'ts':30},
                event('rpc.wait',40,-1)]
        result=self.scan(values)
        self.assertEqual(result['events'],[])
        for key in ('unmatched_end_events','mismatched_end_events','unmatched_begin_events','negative_duration_events'):
            self.assertEqual(result['counts'][key],1,key)

    def test_ambiguous_parent_and_cross_thread_containment_do_not_verify_chain(self):
        values=[event('vllm/distributed/device_communicators/shm_broadcast.py(1): dequeue',0,100,pyid=1),
                event('vllm/distributed/device_communicators/shm_broadcast.py(1): dequeue',0,100,pyid=1),
                event('<built-in method wait of test.Work object>',10,20,pyid=2,parent=1),
                event('<built-in method wait of test.Work object>',10,20,tid=2,pyid=3,parent=1)]
        result=self.scan(values)
        waits=[e for e in result['events'] if e['kind']=='cpu_wait']
        self.assertEqual({e['parent_chain_status'] for e in waits},{'AMBIGUOUS_PARENT','MISSING_PARENT'})
        self.assertFalse(any(e['rpc_wait_confirmed'] for e in waits))

    def test_graph_and_propose_scopes_keep_existing_pairing_kind(self):
        values=[event('vllm_ascend/worker/v2/spec_decode/dspark/speculator.py(410): propose'),
                event('vllm_ascend/worker/v2/aclgraph_utils.py(174): run_fullgraph'),
                event('vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py(86): run_fullgraph')]
        result=self.scan(values)
        self.assertEqual({e['swimlane_kind'] for e in result['events']},{'outer_propose','main_graph','draft_graph'})

    def test_verified_prefix_survives_missing_root_without_claiming_full_chain(self):
        values=[event('vllm/distributed/device_communicators/shm_broadcast.py(1): dequeue',0,100,pyid=2,parent=999),
                event('contextlib.py(100): __enter__',1,98,pyid=3,parent=2),
                event("<method 'recv' of 'zmq.Socket' objects>",10,20,pyid=4,parent=3)]
        result=self.scan(values)
        wait=next(e for e in result['events'] if e['kind']=='cpu_wait')
        self.assertEqual(wait['parent_chain_status'],'MISSING_PARENT')
        self.assertEqual(wait['verified_ancestor_event_indexes'],[2,1])
        self.assertEqual(wait['ancestor_kinds'],['rpc_dequeue'])
        self.assertFalse(wait['rpc_wait_confirmed'])

    def test_explicit_clock_metadata_retains_proof_but_does_not_infer_verification(self):
        values=[{'ph':'M','name':'clock.bridge','pid':1,'args':{'clock_domain':'node0','run_id':'r1','cross_rank_clock_verified':False}},
                event('clock.bridge',0,0,args={'clock_domain':'calibrated-group','cross_rank_clock_verified':True,
                        'cross_rank_clock_uncertainty_ns':400,'group_id':'dp16','run_id':'r1'},cat='user_annotation')]
        result=self.scan(values)
        self.assertEqual(result['events'],[])
        self.assertEqual(len(result['clock_evidence']),2)
        a,b=result['clock_evidence']
        self.assertFalse(a['logical_ids']['crossrankclockverified'])
        self.assertTrue(b['logical_ids']['crossrankclockverified'])
        self.assertEqual(b['logical_ids']['crossrankclockuncertaintyns'],400)
        self.assertEqual(b['logical_ids']['groupid'],'dp16')

    def test_expected_hash_and_stability_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'trace_view.json';path.write_text('[]',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                rpc.scan_trace(core,path,0,'0'*64)
            for invalid in ('',None,'abc'):
                with self.assertRaisesRegex(ValueError,'SHA256'):
                    rpc.scan_trace(core,path,0,invalid)
            original=core.residual_iter_trace_events
            def changing(*args,**kwargs):
                yield from original(*args,**kwargs)
                path.write_text('[ ]',encoding='utf-8')
            with patch.object(core,'residual_iter_trace_events',side_effect=changing):
                with self.assertRaisesRegex(ValueError,'changed'):
                    rpc.scan_trace(core,path,0,hashlib.sha256(b'[]').hexdigest())

    def test_explicit_EngineCore_stages_and_executor_submit_not_Worker_execute(self):
        values=[event('stage=schedule batch_id=7',0,10,cat='user_annotation'),
                event('stage=execute_model.submit batch_id=7',20,10,cat='user_annotation'),
                event('marker',30,20,cat='user_annotation',args={'stage':'output.wait','result_batch_id':'old-6'}),
                event('vllm/v1/executor/multiproc_executor.py(1): execute_model',60,10),
                event('vllm/v1/worker/gpu/model_runner.py(1): execute_model',70,10)]
        result=self.scan(values)
        self.assertEqual([e['kind'] for e in result['events']],['engine_schedule','engine_submit','engine_output_wait','rpc_submit','worker_execute'])
        self.assertEqual(result['events'][2]['logical_ids']['resultbatchid'],'old-6')


if __name__=='__main__':
    unittest.main()
