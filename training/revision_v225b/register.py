"""Bind a separate development contrast. No path here opens the original test outcomes."""
import time
from .common import *
from . import execute,port
from training.revision_v225 import packets,fit,recovery

def register():
    check(not any(x.exists() for x in (AUTH,PLAN,REGISTER,BUNDLE,STORE,LOCK)),'No re-registration')
    design=dict(cycle=CYCLE,methods=list(port.ARMS),parents=4,starts=32,seed=225908,
      population='Four new independent setups sampled by the wider prior protocol and previous exclusion rules. Both familiar center obstructions. Every arm executes in its own simulation state with the same seven menu arguments, actuator limits and budget. Randomized order. Keep all failures. No new-condition or confirmation evidence.',
      lineage='Use only 28 fresh A_fit hand observations and their own causal predictions, 56 B_old_fit placement opportunities and 42 route_fit executions from the old practice experiment. Frozen 2.2.5 weights and camera paths. No calibration, screening, repair, live-candidate, held, external or other outcomes as learning data. This is exploratory design informed by earlier performance and training-only diagnostics. No tuning on these new starts.',
      primary='Replace the pre-pickup value by expectation over the four previously observed holds for the same intent, conditioned by causal visual appearance and the combined predicted effect. No new hand labels. Marginalize the opening and withdrawal experience via a normalized product of hand and fixture similarity. Average all three seeds after weighting by the same learned skill support. Keep the original recurrent policy path from the first motion onward.',
      formula='A weights softmax of minus half the sum of squared normalized distances for the current restricted key and 64-value summary to same-command stored pickups. B weights softmax of minus 4 times squared fixture distance minus 2.5 times the sum of squared hand pixel and 4D reader distances. All distances Euclidean with separate train-only median scales. Exclude missing conditional targets, retain counts. Estimate probability of confirmed opening and clear withdrawal only. Preserve all original masks. Use the original smoothed transport factor once.',
      rivals='Parent, a direct sensor kernel trained on observed route_fit completion with the identical visual fixture distance and same-action entries, and a cyclic exchange of arrival distributions. All other learned policy calls unchanged. There are no condition or motion tags in the input. The direct model is the main shortcut control.',
      gate='Charge all starts. Require at least 6/8 actual clear withdrawals with at least one per fixture. For incremental evidence require eight matched pairs per control and more wins than lost wins against every control separately. Match reset observations within 2 mm, 2 degrees and 0.0001 joint difference. Only independently confirmed first-attempt placement after sensor lock can receive physical credit. An equally successful direct model limits the world-model claim. Four parents support a development result only.',
      protocol='Freeze and lock first, independently replay every native exposure and command. No qualification, admission or change to the previous system. Charge any incomplete slot and do not replace it. Serial launch with 14000 MiB host, 12000 MiB GPU and 20 GB disk reserve and at least 5000 MiB host and 15 GB disk before a new lease. Store native RGB and signed readbacks. Report first enrolled setup on both fixtures, plus first failure if any.',
      privileged=False,seating_fit=False,promotion=False,confirmation=False)
    publish(PLAN,design)
    src=[ROOT/x for x in ('REVISEWAM_2_2_ARCHITECTURE_DESIGN.md','REVISEWAM_2_2_2_PROTOCOL.md')]
    src.extend([HERE/(k+'.py') for k in ('common','build','register','kernel','port','readout','execute','external','tests/test_kernel')])
    for role in ('A_fit','B_old_fit','route_fit'):src.append(packets.index(role))
    src.extend([packets.CHECKPOINT,packets.FIT_AUTH,recovery.RECEIPT,port.port.BUNDLE])
    sources={**load(packets.FIT_AUTH)['sources'],**load(recovery.RECEIPT)['sources'],
           **load(LEGACY/'live-design.json')['sources'],**hashes(src)}
    verify(ROOT,sources)
    rows=execute.schedule()
    publish(AUTH,dict(plan=digest(PLAN),sources=sources,rows=digest(serial(rows)),created=time.time_ns()))
    print('Registered',len(rows),'starts')

if __name__=='__main__':register()
