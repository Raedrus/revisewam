"""Only causal actor inputs enter this subprocess. No training archives are mounted."""
from multiprocessing import Pipe
import os
import subprocess
import shutil
import sys
import numpy as np
from training.revision_v2.executor import Broker
from training.revision_v2.policy import pack
from training.revision_v2.contracts import array
from training.revision_v2.isolation import ALLOW
from training.revision_v21.invocation import START,CONTINUE,WIDTH
from .contracts import ROOT,HERE,digest,check,publish,load,verify


def runtime_files():
    return ([ROOT/'training/revision_v2'/name for name in (*ALLOW,'feedback.py')]+
            [ROOT/'training/revision_v21'/(name+'.py') for name in ('__init__','actors','events','invocation')]+
            [ROOT/'sim'/(name+'_mount.py') for name in ('workspace','wrist')]+
            [HERE/(name+'.py') for name in ('__init__','release_worker','release_actor')])


def packet(p,pixel,mode,features):
    check(p.stage==2 and mode in (START,CONTINUE),'Invalid PLACE request')
    body=bytes([mode])+pack(p,pixel)
    if mode==START:
        return body+array(np.asarray(features,dtype='<f8'),(6,),np.float64).tobytes()
    check(features is None,'Cannot change optical context')
    return body


class ReleaseClient(Broker):
    def __init__(self,root,source,manifest,context):
        check(not any(root.iterdir()) and manifest==load(source/'bundle.json'),'Wrong policy source')
        verify(source,manifest)
        for path in runtime_files():
            target=root/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
        for name in ('sim','training'):(root/name/'__init__.py').touch()
        for name in manifest:
            dest=root/'weights'/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,dest)
        publish(root/'weights/bundle.json',manifest)
        publish(root/'weights/context.json',context)
        publish(root/'runtime.json',{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()})
        self.identity=digest(root/'runtime.json')
        self.features=None
        self.channel,child=Pipe()
        self.process=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.release_worker',
            str(child.fileno())],cwd=root,pass_fds=(child.fileno(),),
            env={**os.environ,'PYTHONPATH':str(root),'PYTHONNOUSERSITE':'1'})
        child.close()
        try:check(self.channel.poll(90) and self.channel.recv_bytes()==self.identity.encode(),'Unverified actor')
        except BaseException:
            self.channel.close()
            self.process.kill()
            self.process.wait()
            raise

    def predict(self,p,pixel,mode):
        wire=packet(p,pixel,mode,self.features)
        self.features=None
        self.channel.send_bytes(wire)
        check(self.channel.poll(10),'Timeout')
        result=array(np.frombuffer(self.channel.recv_bytes(WIDTH*4),np.float32),(WIDTH,))
        return result,digest(wire)
