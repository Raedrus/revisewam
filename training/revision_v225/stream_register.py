"""Precommit an independent development test of on-task hand forecast revision."""
import time
from .common import *
from . import stream as t,live


def register():
    check(not any(x.exists() for x in (t.PLAN2,t.DESIGN2,live.RECORDS,live.LOCK,t.MEMORY)),'Already exposed')
    cfg=dict(model_plan=digest(live.PROTOCOL),seed={t.FIT:225860,t.TEST:225876},
        question='Can a small score-free forecast revision use observed grips from ordinary self-chosen trials and improve later predictions? This is a developmental FORECAST candidate, not blind diagnosis or promotion.',
        environment='Use the same two familiar center-obstruction fixtures, actor and camera versions. No new fixture or confirmation exposure. Generate one free setup per parent with the preceding wider bounds. Keep all ancestors and images disjoint. Serial collection with the exact main host, GPU, disk and lease floors.',
        fit='Eight fresh independent parent groups, alternating the two fixtures. Use the frozen world controller for one complete ordinary attempt each. The model chooses its skill and grasp. Only measured arrivals provide a label. Use only the public menu index, three locked distributions at pickup and three frozen hand-reader cells observed at arrival. No task grade, no placement gradients, no table identifiers. Retain missed handoffs without filling labels. No new image model, action, hold cell or motor update.',
        rule='Per command, estimate the cell distribution after a prior of strength four and one vote per measured arrival. Apply the exponential tilt on current support. Require at least three observations, positive leave-one-parent-out Brier gain for all three seeds, and positive average improvement on over half the held parents. Insufficient evidence returns exact KEEP. Freeze one anonymous count matrix per seed before assigning later trials.',
        evaluation='Eight additional independent setups with one parent and one candidate execution each. Freeze both controllers, use the full decision journal, do not write memory from evaluation. Match resets within inherited tolerances and report all attempts, action changes, release wins and losses. Compare both predicted distributions on the same candidate start and its own executed action. Code-space Brier is summed over cells, averaged over three seeds, lower is better. No model selection from these pairs. The raw arrival is available only after a real invocation.',
        authority='Separate engineering stream using repair_fit in the pickup lane then intervention_test in the route lane. No automatic admission, no promotion, no reserved SELECT or VERIFY, no M4 or M5 claim. No seat labels or simulator state. No repeated leases. Stop after one candidate.',
        confirmation=False,promotion=False,privileged=False,seating=False)
    files=[HERE/(k+'.py') for k in ('stream','stream_read','stream_register','revision','revised_port','tests/test_revision')]
    publish(t.PLAN2,cfg)
    publish(t.DESIGN2,dict(created=time.time_ns(),plan=digest(t.PLAN2),sources=hashes(files)))


if __name__=='__main__':register()
