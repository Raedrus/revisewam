"""Only causal actor inputs enter this subprocess. No training archives are mounted."""
from multiprocessing import Pipe
import os
import subprocess
import shutil
import sys
from .contracts import ROOT,HERE,digest,check,publish,load,verify


from .release_client import ReleaseClient,runtime_files as original


def runtime_files():
    return [p for p in original() if p.name!='release_worker.py']+[HERE/(k+'.py') for k in
            ('finish_head','completion_worker','completion_response_worker')]


class ResponseClient(ReleaseClient):
    def __init__(self,root,source,manifest,context,readout,extra):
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
        check(set(extra)=={'finish.pt'} and extra==load(readout/'bundle.json'),'Unregistered finish readout')
        verify(readout,extra)
        (root/'readout').mkdir()
        for name in extra:
            check('/' not in name and name not in ('.','..'),'Unsafe artifact name')
            shutil.copyfile(readout/name,root/'readout'/name)
        publish(root/'readout/bundle.json',extra)
        publish(root/'runtime.json',{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()})
        self.identity=digest(root/'runtime.json')
        self.features=None
        self.channel,child=Pipe()
        self.process=subprocess.Popen([sys.executable,'-B','-u','-m','training.revision_v22.completion_response_worker',
            str(child.fileno())],cwd=root,pass_fds=(child.fileno(),),
            env={**os.environ,'PYTHONPATH':str(root),'PYTHONNOUSERSITE':'1'})
        child.close()
        try:check(self.channel.poll(90) and self.channel.recv_bytes()==self.identity.encode(),'Unverified actor')
        except BaseException:
            self.channel.close()
            self.process.kill()
            self.process.wait()
            raise

