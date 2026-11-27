"""Writes BENCH_DATA/<case>.variants.json (the case's variants) for the Julia and MSPPy runners
(export.py writes it too). Usage: python sddpjl/variants.py <case>"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import data_base, load_case
name = sys.argv[1]
with open(data_base(name) + ".variants.json", "w") as f:
    json.dump(load_case(name).variants(), f)
