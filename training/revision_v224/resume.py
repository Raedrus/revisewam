"""Resume unspent starts with the missing PickupV2 symbol explicitly supplied."""
from .collect import *
from training.revision_v2.contracts import PickupV2
from .interruption import verify_recovery


def execute(env,folder,row,broker,shadow):
    trace=Trace(Logged(env),folder,env.prepare(row),'actor')
    agent=Observed(broker,shadow,trace)
    with (folder/'readback.bin').open('xb',buffering=0) as trace.readback:
        try:status=executor.run_policy(trace,PickupV2(*row['goal']),agent)
        except effects.StopBeforePlace:
            check(trace.info['arrived'] and agent.started=={0,1},'Wrong ending')
            status='pickup_only'
    check(len(trace.targets)==len(trace.env.rows) and 0 in agent.started,'Unexpected trace')
    trace.finish(status)
    return status


def recorder(rows):return ledger.Recorder(CYCLE,PLAN,rows,load(MOTION)['identity'],STORE,history())


def acquire():
    rows=ready()
    book=recorder(rows)
    todo=[r for r in rows if r['slot'] not in book.book.sources]
    if not todo:return
    release_rollin.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with base.lease(1),port.forecaster() as shadow:
        broker=executor.Broker(roles.ACTOR)
        try:
            check(broker.identity==cfg()['actor'],'Wrong actor')
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
            from sim.revisewam_v2.preparation import make
            env=make('tray')
            for r in todo:
                check(host_available()>5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
                folder=STORE/r['slot']
                claim(folder,r,digest(MOTION))
                status=execute(env,folder,r,broker,shadow)
                book.capture(folder.name,status)
                print('SIGNED',len(book.records),len(rows),flush=True)
        finally:broker.close()



if __name__=='__main__':
    try:
        verify_recovery()
        acquire()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
