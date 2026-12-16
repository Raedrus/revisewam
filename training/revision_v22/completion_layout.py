"""Preserve native column-major inverse-Jacobian arithmetic in the CPU-hosted replay.

Only the reference calculation changes. No policy worker or acceptance test changes.
"""
from dataclasses import replace
import sys
import time
from unittest.mock import patch
import torch
from . import completion_port as port
from .contracts import HERE,ROOT,OUT,verify,check,load,hashes,publish,digest

AUTH=port.fit.REPORT/'layout-authority.json'
FAILED=port.fit.REPORT/'first-parity-failure.log'
original=port.reference


def reconstructed(models,readout,cache,index):
    x=cache.x
    inv=x['pinv'][index]
    # robot() returns solve(...).T. The float values survive stacking in the archive
    # but serialization makes that matrix row-major, changing the CUDA reduction.
    native=inv.T.contiguous().T
    check(inv.shape==(7,6) and native.stride()==(1,7) and torch.equal(inv,native),'Different Jacobian')
    single={k:x[k][index:index+1] for k in ('pinv','b','frame')}
    single['pinv']=native[None]
    return original(models,readout,replace(cache,x=single),0)


def register():
    before=OUT/'completion/logs/port-replay.log'
    check(not AUTH.exists() and not port.RESULT.exists() and
          'ValueError: Export changed a command' in before.read_text(),'Unexpected failure')
    verify(ROOT,load(port.AUTH)['sources'])
    publish(FAILED,before.read_bytes())
    paths=[port.AUTH,port.fit.RESULT,FAILED,HERE/'completion_layout.py',
           ROOT/'training/revision_v2/features.py',HERE/'tests/test_completion_layout.py']
    publish(AUTH,dict(sources=hashes(paths),created=time.time_ns(),trials=0,training=False,live=False,
        change='Reconstruct native inverse-Jacobian matrix layout in the reference only. No tolerance or worker change.'))


def verify_code():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(port.AUTH)['sources'])


def run():
    verify_code()
    with patch.object(port,'reference',reconstructed):
        return dict(port.run(),layout=digest(AUTH))


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='replay':publish(port.RESULT,run())
    elif op=='verify':check(load(port.RESULT)==run(),'Changed isolated replay')
    else:raise ValueError('Unknown stage')


if __name__=='__main__':main()
