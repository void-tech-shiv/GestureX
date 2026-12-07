import pytest
from gesturex.benchmarks import measure,summarize

def test_summary():
    s=summarize([10,20,30])
    assert s['samples']==3 and s['mean_ms']==20 and s['throughput_per_s']==50
    assert s['p95_ms']==pytest.approx(29)
    with pytest.raises(ValueError): summarize([0])

def test_counts():
    calls=[]
    rows=measure(lambda:calls.append(1),warmup=2,runs=3,iterations=4)
    assert len(calls)==14 and len(rows)==12 and rows[-1]['run']==3
    assert all(r['ms']>0 for r in rows)
