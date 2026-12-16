"""Bind a sensor-only comparison to one durable, unrepeated alarm.

This is a software admission boundary. It cannot fit a child or collect motion.
"""
from .monitor_lock import LockedMonitor
from .sensor_panel import SensorCompetition
from .contracts import check,serial,digest,load,HERE
from training.revision_v21.forks import durable


class AlarmRound(SensorCompetition):
    def __init__(self,path,store,trust,monitor_root,monitor_folder):
        super().__init__(path,store,trust)
        self.monitor=LockedMonitor(monitor_folder,monitor_root)
        self.claim=self.monitor.folder/'comparison.json'

    def _binding(self,head,model):
        state=self.monitor.inspect(head)
        spec=self.monitor._spec()
        check(spec['model']==model and spec['allocator']==self.trust.allocator and
              spec['sensor_key']==self.trust.scorer and state['alarm'] and not state['pending']
              and state['blocks']>0 and state['decision'] is None,'No matching causal alarm')
        last=state['history'][-1]
        check(last['crossing'] and last['ranking'] and last['ranking'][0] in last['crossing'],
              'Alarm without hypotheses')
        return dict(monitor=self.monitor.root,head=head,model=model,evidence=digest(serial(state)),
                    ranking=last['ranking'],crossing=last['crossing'],observed=state['charged'],
                    spent=state['spent'],authority=self.trust.key,code=digest(HERE/'alarm_round.py'))

    def start(self,*,head,**args):
        check(not self.claim.exists() and 'alarm' not in args,'Alarm claimed or caller-supplied diagnosis')
        binding=self._binding(head,args['parent'])
        excluded=set(binding['spent'])
        for key in ('prior_slots','excluded'):
            check(len(args[key])==len(set(args[key])),'Duplicate prior evidence')
            args[key]=sorted(excluded|set(args[key]))
        check(type(args['practice']) is int and args['practice']>=0,'Unknown adaptation cost')
        args['practice']+=binding['observed']
        root=super().start(alarm=digest(serial(binding)),**args)
        # An incomplete reservation can never lead to SELECT. The first exclusive
        # claim owns this alarm even in concurrent processes or after a crash.
        durable(self.claim,dict(round=root,alarm=digest(serial(binding))))
        durable(self.path/'alarm.json',binding)
        return root

    def _verify_binding(self,root,m):
        receipt=load(self.path/'alarm.json')
        check(not self.claim.is_symlink() and not (self.path/'alarm.json').is_symlink() and
              load(self.claim)==dict(round=root,alarm=m['alarm']) and digest(serial(receipt))==m['alarm'] and
              self._binding(receipt['head'],m['parent'])==receipt,'Unverified alarm or stale model')
        check(all(set(receipt['spent'])<=set(m[k]) for k in ('prior_slots','excluded')) and
              m['practice']>=receipt['observed'],'Lost charges')

    def reserve(self,root,role,slots):
        self._verify_binding(root,self.manifest(root))
        return super().reserve(root,role,slots)

    def replay(self,m,role):
        self._verify_binding(digest(self.path/'parent.json'),m)
        return super().replay(m,role)

    def submit_sensor_panel(self,root,*args,**kwargs):
        self._verify_binding(root,self.manifest(root))
        return super().submit_sensor_panel(root,*args,**kwargs)
