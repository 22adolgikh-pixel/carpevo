"""Offline checks, including the actual copy routine. No Docker, server or network required."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import studio75 as t


class Trial(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.src, self.dst = self.root/'original', self.root/'trial'
        self.dst.mkdir()
        (self.src/'work').mkdir(parents=True)
        (self.src/'work'/'one.json').write_text('ok')
        (self.src/'users.json').write_text('{"owner":{}}')

    def copy(self, *args, success=True):
        code = t.COPY.replace("'/original'",repr(str(self.src))).replace("'/trial'",repr(str(self.dst)))
        v = subprocess.run([sys.executable,'-c',code,*args], input=json.dumps(t.DEMO),
                           text=True, capture_output=True)
        self.assertEqual(v.returncode==0, success, v.stderr)

    def test_trial(self):
        self.copy('--check')
        self.assertFalse(list(self.dst.iterdir()))
        self.copy()
        p=json.loads((self.dst/'recon/demo_qaraqasli.json').read_text())
        self.assertEqual((len(p['field_items']),len(p['repeats'])),(36,32))
        self.assertEqual((self.dst/'rug_rect/demo_qaraqasli.jpg').read_bytes(),
                         (self.dst/'rug_lib/img/demo_qaraqasli.jpg').read_bytes())
        (self.dst/'work/one.json').write_text('changed')
        self.assertEqual((self.src/'work/one.json').read_text(),'ok')
        self.copy(success=False)

    def test_duplicate(self):
        (self.src/'rugs').mkdir()
        (self.src/'rugs/demo_qaraqasli.json').write_text('untouched')
        self.copy('--check',success=False)
        self.assertFalse(list(self.dst.iterdir()))

    def test_link(self):
        (self.src/'work/link').symlink_to(self.src/'users.json')
        self.copy(success=False)

    def test_user_check(self):
        (self.src/'users.json').unlink()
        self.copy(success=False)

    def exercise(self,fail):
        state=self.root/'state'
        running={'old'}
        volume=None
        events=[]
        def docker(*a,**kw):
            nonlocal volume
            events.append(a)
            if a[0]=='ps':
                if 'volume=live' in a: return 'old' if 'old' in running else ''
                if a[-1].startswith('label=studio75='): return 'trial' if 'trial' in running else ''
                return 'old'
            if a[0]=='volume':
                volume=a[2]
                return volume
            if a[0]=='stop':
                running.remove(a[-1])
                return a[-1]
            if a[0]=='start':
                running.add(a[-1])
                return a[-1]
            if a[0]=='run' and '-d' in a:
                self.assertIn('type=volume,src='+volume+',dst=/app/data,volume-nocopy',a)
                self.assertNotIn('--env-file',a)
                running.add('trial')
                return 'trial'
            if a[0]=='run' and 'nginx' in a:
                self.assertIn('http://cps:8000/api/health',a[-1])
                return ''
            if a[0]=='run':
                self.assertIn('live:/original:ro',a)
                if fail=='copy' and '-i' in a: raise RuntimeError('test')
            if a[0]=='network' and fail=='network': raise RuntimeError('test')
            return ''
        def inspect(cid):
            return dict(State={'Running':cid in running},NetworkSettings={'Networks':{'nginx':{'Aliases':['cps']}}},
                        HostConfig={'RestartPolicy':{'Name':'unless-stopped'}},
                        Mounts=[dict(Destination='/app/data',Type='volume',Name='live'),
                                dict(Destination='/app/scans',Type='volume',Name='scans')])
        def health(cid,test):
            if test and fail=='health': raise RuntimeError('test')
        sp=MagicMock()
        sp.check_output.return_value=t.SHA
        sp.Popen.return_value.__enter__.return_value.wait.return_value=0
        with patch.multiple(t,STATE=state,inspect=inspect,docker=docker,health=health,sp=sp):
            if fail:
                with self.assertRaisesRegex(RuntimeError,'test'): t.start()
            else:
                t.start()
                self.assertEqual(running,{'trial'})
                t.back()
            self.assertEqual(running,{'old'})
            self.assertFalse(state.exists())
            self.assertFalse(any('rm' in a for a in events))

    def test_switch(self): self.exercise('')
    def test_copy_failure(self): self.exercise('copy')
    def test_network_failure(self): self.exercise('network')
    def test_health_failure(self): self.exercise('health')


if __name__=='__main__': unittest.main()
