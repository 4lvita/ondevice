import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from benchmark.dataset_manager import sample_mobile
from benchmark.grounding import inside, point, payload
from benchmark.runner import history, request, report, run_dir
from benchmark.server_manager import server, stop


class GroundingTests(unittest.TestCase):
    def test_boundary(self):
        bbox = [.25, .25, .75, .75]
        for p in ([.25,.25], [.75,.75], [.25,.75]):
            self.assertTrue(inside(p,bbox))
        self.assertFalse(inside([.2499,.75],bbox))

    def test_scale_is_set_by_contract(self):
        self.assertEqual(point('[1,1]', 'qwen08','smoke'), [1,1])
        for alias in ['qwen08','qwen2']:
            self.assertEqual(point('```json\n[{"point_2d":[1,1]}]\n```',alias,'evaluation'), [.001,.001])
        call = '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[250,510]}}</tool_call>'
        self.assertEqual(point(call,'owl2','evaluation'), [.25,.51])
        with self.assertRaises(ValueError):
            point(call+call,'owl2','evaluation')

    def test_invalid(self):
        for raw in ('null','[[1,1],[0,0]]','[2,0]','[NaN,0]','[Infinity,0]','[-1,1]','[true,0]','bad'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                point(raw,'qwen08','smoke')

    def test_sample(self):
        rows=[dict(row=dict(data_source=p), i=i) for i,p in enumerate(['ios','web','android']*10)]
        a=sample_mobile(rows,10,42)
        self.assertEqual(a,sample_mobile(rows,10,42))
        self.assertFalse(any(r['row']['data_source']=='web' for r in a))

    @patch('benchmark.grounding.image_url',return_value='data:image/png;base64,test')
    def test_prompts(self, _):
        row=dict(image='img',image_sha256='sha',instruction='click clock',bbox_xyxy_norm=[.65,.65,.70,.70])
        for a in ('qwen08','qwen2','owl2'):
            msg=payload(a,row,'evaluation')['messages']
            self.assertIn('click clock',str(msg))
            self.assertNotIn('0.65',str(msg))
            self.assertIn('computer_use' if a=='owl2' else 'point_2d', str(msg))

    @patch('benchmark.runner.payload',return_value={})
    @patch('benchmark.runner.requests.post')
    def test_transport(self, post, _):
        row=dict(sample_id='x',platform='ios',language='en',bbox_xyxy_norm=[0,0,1,1],instruction='click')
        for error,status in [(requests.Timeout(),'timeout'),(requests.ConnectionError(),'server_error')]:
            post.side_effect=error
            self.assertEqual(request('owl2','url',row,'smoke',1,'sha')['status'],status)

    def test_recovery_and_denominators(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            manifest=dict(models={'qwen08':{}},groups={'a':['ios','en'],'b':['ios','en']},
                          config={'track':'smoke'},batches=[])
            (d/'manifest.json').write_text(json.dumps(manifest))
            row=dict(model='qwen08', sample_id='a',status='valid',correct=True)
            (d/'predictions.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n{')
            self.assertEqual(len(history(d)),2)
            report(d)
            import csv
            with (d/'metrics.csv').open() as f:
                result=next(csv.DictReader(f))
            self.assertEqual(result['completed'],'1')
            self.assertEqual(result['correct_planned'],'0.5')
            self.assertEqual(result['correct_valid'],'1.0')

    @patch('benchmark.server_manager.socket.socket')
    @patch('benchmark.server_manager.subprocess.Popen')
    def test_port_conflict(self, spawn, sock):
        sock.return_value.__enter__.return_value.bind.side_effect=OSError('busy')
        with self.assertRaises(OSError), server('qwen08',Path('.'),{},'smoke',print):
            self.fail()
        spawn.assert_not_called()

    @patch('benchmark.server_manager.gpu',return_value='memory')
    @patch('benchmark.server_manager.socket.socket')
    @patch('benchmark.server_manager.subprocess.Popen')
    @patch('benchmark.server_manager.os.killpg')
    def test_failed_start_cleanup(self, kill, spawn, _sock, _gpu):
        spawn.return_value.poll.return_value=2
        spawn.return_value.pid=1234
        with tempfile.TemporaryDirectory() as td, self.assertRaises(RuntimeError), server('qwen08',Path(td),{},'smoke',lambda e:None):
            self.fail()
        self.assertEqual(kill.call_args.args[0],1234)
        self.assertTrue(spawn.call_args.kwargs['start_new_session'])

    def test_resume_guards(self):
        from argparse import Namespace
        from benchmark import runner
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp)
            (work/'results').mkdir()
            (work/'benchmark').mkdir()
            (work/'preprocessor_config.json').write_text('{}')
            (work/'model.json').write_text(json.dumps(dict(snapshot=temp,revision='sha')))
            row=dict(sample_id='a',platform='ios',language='en')
            dataset=dict(samples=[row],seed=42,revision='sha')
            (work/'manifest.json').write_text(json.dumps(dataset))
            args=Namespace(resume=None,models='qwen08',limit=1,track='smoke',concurrency=1,parallel_models=1,dry_run=False)
            with patch.object(runner,'server_command',return_value=['vllm']), patch.object(runner,'ROOT',work), patch.object(runner,'OUT',work), patch.object(runner,'manifest_path',return_value=work/'model.json'), patch.object(runner,'server',return_value=nullcontext('url')) as start, patch.object(runner,'request',return_value=dict(model='qwen08',sample_id='a',status='valid',correct=True)):
                runner.run(args)
                args.resume=next((work/'results').iterdir()).name
                runner.run(args)
                self.assertEqual(start.call_count,1)
                dataset['seed']=41
                (work/'manifest.json').write_text(json.dumps(dataset))
                with self.assertRaisesRegex(ValueError,'configuration mismatch'):
                    runner.run(args)
