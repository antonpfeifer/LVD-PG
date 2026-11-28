"""Independent two-head probability check, including gzip and missing positions."""
from pathlib import Path
import tempfile,gzip,math
import numpy as np
from core import Circuit,lse
from evaluate import metric

def log(x):return format(math.log(x),'.17g')
text='\n'.join(['jpc 6',f'C 0 0 1 {log(.2)} {log(.8)}',f'C 1 0 2 {log(.6)} {log(.4)}',
 'P 2 0 2 0 1',f'C 3 0 1 {log(.7)} {log(.3)}','P 4 0 2 3 1',f'S 5 0 2 2 {log(.5)} 4 {log(.5)}'])+'\n'
x=np.array([[0,0],[1,1],[-1,1],[0,-1],[-1,-1]],dtype=np.int64)
expected=np.array([[.12,.42],[.32,.12],[.4,.4],[.2,.7],[1.,1.]])
with tempfile.TemporaryDirectory() as tmp:
 paths=[Path(tmp)/'tiny.jpc',Path(tmp)/'tiny.jpc.gz'];paths[0].write_text(text)
 with gzip.open(paths[1],'wt') as stream:stream.write(text)
 for path in paths:
  pc=Circuit(path);actual=pc.evaluate(x)
  assert np.allclose(np.exp(actual),expected,rtol=1e-13,atol=1e-15)
  uniform=lse(actual,axis=1)-math.log(2)
  assert np.allclose(np.exp(uniform),expected.mean(axis=1),rtol=1e-13)
  weighted=lse(actual+np.log(np.array([.25,.75]))[None,:],axis=1)
  assert np.allclose(np.exp(weighted),expected@np.array([.25,.75]),rtol=1e-13)
  m=metric(uniform,np.array([2,2,1,1,0]))
  assert math.isclose(float(m['perplexity']),math.exp(-np.log(expected.mean(1)).sum()/6),rel_tol=1e-12)
print('PASS: plain/gzip circuits match independent probabilities; heads and missing positions marginalized; Decimal metrics verified')
