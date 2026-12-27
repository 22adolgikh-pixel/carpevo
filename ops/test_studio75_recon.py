"""Use Python with Studio dependencies. Exercise the demo on a private temporary directory."""
import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, main

from fastapi import FastAPI
from fastapi.testclient import TestClient
import studio75 as trial
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cps'))
import recon
from tools import recon_backup


class Demo(TestCase):
    def test_edits_restore(self):
        rid = 'demo_qaraqasli'
        url = '/api/rugs/'+rid+'/recon'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            import base64, zlib
            for key,blob in trial.DEMO.items():
                f = data/key
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_bytes(zlib.decompress(base64.b64decode(blob)))
            img = data/'rug_lib/img/demo_qaraqasli.jpg'
            img.parent.mkdir(parents=True)
            img.write_bytes((data/'rug_rect/demo_qaraqasli.jpg').read_bytes())
            def open_studio(d):
                app=FastAPI()
                recon.install(app,str(d),lambda i:json.loads((d/'rugs'/(i+'.json')).read_text()),
                              lambda i:json.loads((d/'rug_rect'/(i+'.q.json')).read_text()),lambda req:'audit')
                return TestClient(app)
            c=open_studio(data)
            first=c.get(url).json()
            self.assertFalse(any(first['stale'].values()))
            self.assertFalse(first['readonly'])
            p=first['project']
            self.assertEqual((p['v'],len(p['repeats']),len(p['field_items'])),(5,32,36))
            body=dict(action='repeat_update',base_rev=p['rev'],id=p['repeats'][0]['id'],phase=3)
            self.assertEqual(c.post(url,json=body).status_code,200)
            self.assertEqual(c.post(url,json=body).status_code,409)
            q=open_studio(data).get(url).json()['project']
            self.assertEqual(q['repeats'][0]['phase'],3)
            self.assertEqual(q['repeats'][1:],p['repeats'][1:])
            self.assertEqual(q['field_items'],p['field_items'])
            dest=root/'private'
            self.assertEqual(recon_backup.snapshot(data,dest)['files'],5)
            restored=Path(recon_backup.restore(dest,root/'new')['data'])
            r=open_studio(restored)
            self.assertEqual(r.get(url).json()['project'],q)
            undo=r.post(url,json=dict(action='undo',base_rev=q['rev'])).json()['project']
            self.assertEqual(undo['repeats'],p['repeats'])
            self.assertEqual(c.get(url).json()['project'],q)


if __name__=='__main__': main()
