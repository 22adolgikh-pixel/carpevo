"""Exercise the native save handler with in-memory card storage, no Studio writes."""
import ast
import asyncio
import copy
import json
from pathlib import Path
import threading
import time
import unittest


class BorderDraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (Path(__file__).resolve().parents[1] / "rugs.py").read_text()
        root = ast.parse(source)
        cls.handler = next(n for n in ast.walk(root)
                           if isinstance(n, ast.AsyncFunctionDef) and n.name == "api_rug_save")
        cls.handler.decorator_list = []

    def setUp(self):
        self.card = dict(id="demo", marks=[{"id": "keep"}],
                         layout=dict(bands=dict(cuts=[.3], rings=["minor", "guard"]),
                                     borderDrafts={"right_1": {"updated": 5}}))
        self.original = copy.deepcopy(self.card)
        self.writes = []
        scope = dict(json=json, time=time, Request=object, _lock=threading.RLock(),
                     user=lambda req: "tester", load=lambda rid: copy.deepcopy(self.card),
                     save=self.store, api_rug=lambda rid: self.card,
                     JSONResponse=lambda body, status: status,
                     school_by_type=lambda r: False, rug_rot=lambda r: 0)
        module = ast.Module(body=[self.handler], type_ignores=[])
        exec(compile(module, 'rugs.py', 'exec'), scope)
        self.save_handler = scope['api_rug_save']
        self.body = dict(baseLayout=copy.deepcopy(self.card['layout']),
                         borderDraft=dict(side="top", layer=0, rows=["010", "101"]))

    def store(self, card):
        self.writes.append(card)
        self.card = card

    def post(self, body):
        class Request:
            async def json(self):
                return body
        return asyncio.run(self.save_handler("demo", Request()))

    def test_only_one_layer_changes(self):
        result = self.post(self.body)
        self.assertEqual(result['marks'], self.original['marks'])
        self.assertEqual(result['layout']['bands'], self.original['layout']['bands'])
        self.assertEqual(result['layout']['borderDrafts']['top_0'], self.body['borderDraft'])
        self.assertEqual(result['layout']['borderDrafts']['right_1'], {"updated": 5})
        # A conventional save from an older browser must not erase the new draft.
        self.post(dict(layout=self.original['layout']))
        self.assertIn("top_0", self.card['layout']['borderDrafts'])

    def test_changed_card(self):
        self.card['layout']['bands']['cuts'][0] = .4
        self.assertEqual(self.post(self.body), 409)
        self.assertFalse(self.writes)

    def test_invalid_draft(self):
        for patch in (dict(layer=8), dict(side="other"), dict(rows=["00", "1"]), dict(rows=[])):
            changed = copy.deepcopy(self.body)
            changed['borderDraft'].update(patch)
            self.assertEqual(self.post(changed), 400)
        self.assertFalse(self.writes)
