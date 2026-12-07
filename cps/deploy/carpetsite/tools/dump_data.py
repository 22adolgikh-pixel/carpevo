"""Выгружает DATA.json из build_proto.py (без вшивания в HTML).
python3 dump_data.py SITE_DATA.json SCHEMES.json OUT_DATA.json  — запускать из carpevo/site/proto"""
import json, sys, tempfile, os, importlib.util
spec = importlib.util.spec_from_file_location('bp', 'build_proto.py'); bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)
tmp = os.path.join(tempfile.mkdtemp(), 'x.html')
bp.main(sys.argv[1], sys.argv[2], tmp, 'CarpetDNA')
h = open(tmp).read(); i = h.index('const DATA = ') + 13
D, _ = json.JSONDecoder().raw_decode(h[i:])
json.dump(D, open(sys.argv[3], 'w'), ensure_ascii=False)
print('DATA.json', sys.argv[3])
