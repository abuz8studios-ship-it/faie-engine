"""Independent controller admission/ownership tests. No GPU inference is launched."""
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import sys
import socket
import tempfile
import threading
import time
import unittest

BACKEND = Path(os.environ.get('FAIE_CONTROL_TEST_MODULE', str(Path(__file__).parents[1] / 'backend' / 'faie_gpu_control.py')))
spec = importlib.util.spec_from_file_location('faie_gpu_control', BACKEND)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
GPUController, ControlError = module.GPUController, module.ControlError
G0 = 'GPU-11111111-1111-1111-1111-111111111111'
G1 = 'GPU-22222222-2222-2222-2222-222222222222'


class Child:
    next_pid = 900000
    def __init__(self, argv, **kwargs):
        self.argv, self.kwargs = argv, kwargs
        self.pid = Child.next_pid
        Child.next_pid += 1
        self.returncode = None
        self.terminated = 0
        self.killed = 0
    def poll(self): return self.returncode
    def terminate(self):
        self.terminated += 1
        self.returncode = 0
    def kill(self):
        self.killed += 1
        self.returncode = -9
    def wait(self, timeout=None): return self.returncode


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / 'profiles.json'
        self.children = []
        self.used = {G0: 0, G1: 0}
        self.profiles = [self.profile('a', [G0]), self.profile('b', [G0]), self.profile('c', [G1])]
        self.write()
        self.control = GPUController(self.path, self.root / 'data', telemetry=self.telemetry, popen_factory=self.spawn)

    def tearDown(self):
        self.control.close()
        self.tmp.cleanup()

    def profile(self, name, ids, **extra):
        p = dict(id=name, label=name, argv=[sys.executable, '-c', 'import time; time.sleep(60)'], cwd=str(self.root), gpu_uuids=ids, reserve_mib=600, enabled=True)
        p.update(extra)
        return p

    def write(self):
        self.path.write_text(json.dumps(dict(version=1, profiles=self.profiles)), encoding='utf8')

    def telemetry(self):
        return dict(gpus=[dict(index=i, uuid=g, name='QA GPU', total_mib=1600, used_mib=self.used[g], utilization_pct=0) for i,g in enumerate((G0,G1))], topology=dict(summary='QA only',p2p_read='unsupported',p2p_write='unsupported'))

    def spawn(self, argv, **kwargs):
        p = Child(argv, **kwargs)
        self.children.append(p)
        return p

    def test_uuid_affinity_overrides_parent_environment(self):
        old = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = '99'
        try:
            self.control.start('a')
        finally:
            if old is None: os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else: os.environ['CUDA_VISIBLE_DEVICES'] = old
        env = self.children[0].kwargs['env']
        self.assertEqual(G0, env['CUDA_VISIBLE_DEVICES'])
        self.assertEqual('PCI_BUS_ID', env['CUDA_DEVICE_ORDER'])
        self.assertFalse(self.children[0].kwargs.get('shell', False))

    def test_external_vram_prevents_launch(self):
        self.used[G0] = 500
        with self.assertRaises(ControlError): self.control.start('a')
        self.assertEqual([], self.children)

    def test_distinct_gpus_have_independent_admission(self):
        a, c = self.control.start('a'), self.control.start('c')
        self.assertNotEqual(a['id'], c['id'])
        self.assertEqual(2, len(self.children))

    def test_concurrent_reservations_prevent_overcommit(self):
        barrier = threading.Barrier(2)
        def attempt(name):
            barrier.wait()
            try: self.control.start(name); return True
            except ControlError: return False
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            values = list(pool.map(attempt, ['a','b']))
        self.assertEqual(1, sum(values))
        self.assertEqual(1, len(self.children))

    def test_cannot_stop_unmanaged_pid(self):
        with self.assertRaises(ControlError): self.control.stop('12345')
        self.assertEqual([], self.children)

    def test_stop_changes_only_selected_owned_process(self):
        a, c = self.control.start('a'), self.control.start('c')
        self.control.stop(a['id'])
        self.assertEqual(1, self.children[0].terminated)
        self.assertEqual(0, self.children[1].terminated)
        self.assertIsNone(self.children[1].poll())

    def test_exited_child_not_signalled_and_reservation_released(self):
        a = self.control.start('a')
        self.children[0].returncode = 7
        self.control.state()
        self.control.stop(a['id'])
        self.assertEqual(0, self.children[0].terminated)
        self.control.start('b')
        self.assertEqual(2, len(self.children))

    def test_unknown_profile_cannot_supply_command(self):
        with self.assertRaises(ControlError): self.control.start('python -c bad')
        self.assertEqual([], self.children)

    def test_disabled_profile_rejected(self):
        self.profiles[0]['enabled'] = False
        self.write()
        control = GPUController(self.path, self.root / 'disabled', telemetry=self.telemetry, popen_factory=self.spawn)
        with self.assertRaises(ControlError): control.start('a')

    def test_restart_does_not_adopt_old_workers(self):
        a = self.control.start('a')
        new = GPUController(self.path, self.root / 'data', telemetry=self.telemetry, popen_factory=self.spawn)
        with self.assertRaises(ControlError): new.stop(a['id'])
        self.assertEqual(0, self.children[0].terminated)

    def test_unknown_gpu_rejected_before_spawn(self):
        self.profiles[0]['gpu_uuids'] = ['GPU-33333333-3333-3333-3333-333333333333']
        self.write()
        control = GPUController(self.path, self.root / 'unknown', telemetry=self.telemetry, popen_factory=self.spawn)
        with self.assertRaises(ControlError): control.start('a')
        self.assertEqual([], self.children)

    def test_malformed_profiles_report_admission_error(self):
        for changes in [dict(gpu_uuids=[{}]),dict(cwd=[]),dict(reserve_mib=True),dict(env={'CUDA_VISIBLE_DEVICES':'0'}),dict(argv=['cmd.exe','/c','echo unsafe'])]:
            with self.subTest(changes=changes):
                self.profiles=[self.profile('bad',[G0],**changes)]
                self.write()
                control=GPUController(self.path,self.root/'bad',telemetry=self.telemetry,popen_factory=self.spawn)
                with self.assertRaises(ControlError): control.start('bad')
                state=control.state()
                self.assertFalse(state['profiles'][0]['available'])
                self.assertTrue(state['profiles'][0]['reason'])
        self.assertEqual([],self.children)

    def test_failed_spawn_releases_reservation(self):
        calls = 0
        def fail_once(argv, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1: raise OSError('QA launch failure')
            return self.spawn(argv, **kwargs)
        control = GPUController(self.path, self.root / 'failed', telemetry=self.telemetry, popen_factory=fail_once)
        try:
            control.start('a')
        except (ControlError, OSError):
            pass
        control.start('b')
        self.assertEqual(1, len(self.children))
        control.close()

    def test_paired_profile_cannot_bypass_busy_second_gpu(self):
        self.profiles.append(self.profile('pair', [G0, G1]))
        self.write()
        self.used[G1] = 500
        control = GPUController(self.path, self.root / 'pair', telemetry=self.telemetry, popen_factory=self.spawn)
        with self.assertRaises(ControlError): control.start('pair')
        self.assertEqual([], self.children)

    def test_telemetry_error_fails_closed(self):
        def bad(): raise OSError('QA telemetry unavailable')
        control = GPUController(self.path, self.root / 'no-telemetry', telemetry=bad, popen_factory=self.spawn)
        with self.assertRaises((ControlError, OSError)): control.start('a')
        self.assertEqual([], self.children)

    def test_real_cpu_children_receive_affinity_and_stop_independently(self):
        """Actual OS children, mocked capacity only; does not initialize CUDA."""
        script = 'import json,os,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(),gpu=os.environ.get("CUDA_VISIBLE_DEVICES")))); time.sleep(60)'
        self.profiles = [self.profile('real0', [G0], argv=[sys.executable, '-c', script, str(self.root / 'r0.json')]), self.profile('real1', [G1], argv=[sys.executable, '-c', script, str(self.root / 'r1.json')])]
        self.write()
        control = GPUController(self.path, self.root / 'real', telemetry=self.telemetry)
        try:
            a, b = control.start('real0'), control.start('real1')
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not all((self.root / f'r{i}.json').exists() for i in range(2)):
                time.sleep(.02)
            for i, expected in enumerate((G0,G1)):
                data = json.loads((self.root / f'r{i}.json').read_text())
                self.assertEqual(expected, data['gpu'])
                self.assertEqual((a,b)[i]['pid'], data['pid'])
            stopped = control.stop(a['id'])
            self.assertEqual('stopped', stopped['state'])
            workers = {w['id']: w for w in control.state()['workers']}
            self.assertEqual('running', workers[b['id']]['state'])
        finally:
            control.close()

    def test_noisy_real_cpu_child_log_is_bounded_without_blocking(self):
        marker=self.root/'drained'
        script='import pathlib,sys,time; sys.stdout.buffer.write(b"x"*2500000); sys.stdout.buffer.flush(); pathlib.Path(sys.argv[1]).write_text("ready"); time.sleep(60)'
        self.profiles=[self.profile('noisy',[G0],argv=[sys.executable,'-c',script,str(marker)])]
        self.write()
        control=GPUController(self.path,self.root/'noisy',telemetry=self.telemetry)
        try:
            worker=control.start('noisy')
            deadline=time.monotonic()+5
            while time.monotonic()<deadline and not marker.exists(): time.sleep(.02)
            self.assertTrue(marker.exists(),'stdout must continue draining after the log limit')
            control.stop(worker['id'])
            self.assertLessEqual((self.root/'noisy'/(worker['id']+'.log')).stat().st_size,1024*1024)
        finally:
            control.close()

    def test_unused_loopback_endpoint_can_start(self):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0))
            port=probe.getsockname()[1]
        self.profiles[0].update(endpoint_port=port,model_id='native-qa')
        self.write()
        worker=self.control.start('a')
        self.assertEqual(port,worker['endpoint_port'])
        self.assertEqual('native-qa',worker['model_id'])

    def test_existing_listener_is_not_adopted_or_stopped(self):
        with socket.socket() as listener:
            if hasattr(socket,'SO_EXCLUSIVEADDRUSE'): listener.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            listener.bind(('127.0.0.1',0))
            listener.listen(1)
            port=listener.getsockname()[1]
            self.profiles[0].update(endpoint_port=port,model_id='native-qa')
            self.write()
            with self.assertRaises(ControlError): self.control.start('a')
            self.assertEqual(port,listener.getsockname()[1])
            self.assertEqual([],self.children)

    def test_booting_worker_reserves_endpoint_before_listening(self):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0))
            port=probe.getsockname()[1]
        for profile in (self.profiles[0],self.profiles[2]): profile.update(endpoint_port=port,model_id='native-qa')
        self.write()
        self.control.start('a')
        with self.assertRaises(ControlError): self.control.start('c')
        self.assertEqual(1,len(self.children))


if __name__ == '__main__':
    unittest.main(verbosity=2)
