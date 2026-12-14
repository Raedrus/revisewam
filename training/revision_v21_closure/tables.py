"""Read the closed A2 reports only. Count attempts separately from measured subgroups."""
import sys
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
from statistics import median
from handoff.check_closure21 import M,read,bound,need,sha

def label(mode):
    return {'free':'Free','flat2':'Supported'}[mode]

def interval(x):
    return '—' if not x else f'{min(x):.2f} to {max(x):.2f}'

def display(x):
    return '—' if x is None else f'{x:.3f}'

def main():
    a=read('A2-decision')
    s=read('A3-scope')
    d=read('feasibility')
    bound(s,'verification','A2-decision')
    bound(d,'decision','A2-decision')
    bound(d,'scope','A3-scope')
    bound(d,'authority','feasibility-authority')
    need(s['eligible']==a['eligible'],'Decision changed')
    lines=[]
    def put(*args):
        lines.append(' '.join(map(str,args)))
    rows=d['rows']
    need(len(rows)==len({r['id'] for r in rows})==112,'Lost placements')
    put('# Handoff and switch evidence by condition\n')
    put('[Schedule](A2-assignments.json) · [Frozen calls](A2-predictions.json) · [Independent optical decisions](A2-decision.json) · [First commands](B2-command-replay.json) · [Enrollment](A3-scope.json) · [Diagnostics](feasibility.json)\n')
    put('## All assigned starts\n')
    put('| Pickup | X, Z in mm | Starts | Lifted | Reached | H2 yes | H2 no | H2 unknown | Reference valid | Reference invalid | Reference unknown |')
    put('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for family in ('free','flat2'):
        for g in sorted({tuple(r['goal']) for r in rows}):
            xs=[r for r in rows if r['mode']==family and tuple(r['goal'])==g]
            reached=[r for r in xs if r['arrived']]
            numbers=[len(xs),sum(r['lifted'] for r in xs),len(reached)]
            numbers.extend(sum(r[k] is v for r in reached) for k in ('call','valid') for v in (True,False,None))
            put('|',label(family),'|',f'{g[0]}, {g[1]}','|',' | '.join(map(str,numbers)),'|')
    put('\nOnly reached handoffs receive an H2 and an optical call. A refusal before CARRY remains charged. Each row uses four independent reset groups on two racks. Rows share those same groups.\n')
    put('## Sensor comparisons at the normal end of CARRY\n')
    put('| Pickup | Rack | Check | Admitted valid / valid | Admitted invalid / invalid | Admitted unknown / unknown |')
    put('|---|---|---|---:|---:|---:|')
    for family in ('free','flat2'):
        for rack in ('IO','OI','both'):
            st=a['stats'][family][rack]
            for key,name in [('legacy','Legacy'),('always','Always allow'),('H2','H2')]:
                x=st[key]
                unknown=x['reached']-x['valid']-x['invalid']
                put(f"""| {label(family)} | {rack} | {name} | {x['accepted_valid']}/{x['valid']} | {x['false_accept']}/{x['invalid']} | {x['unknown_accepted']}/{unknown} |""")
    put('\nA denominator of zero means the class was absent. The unconditional check is a shadow comparator only. No check was allowed to start PLACE.\n')
    put('| H2 qualification by pickup | Poses | Groups | Median error in mm | Blackout declined | Occluded declined | Truncated declined | Eligible for A3 |')
    put('|---|---:|---:|---:|---:|---:|---:|---|')
    for family in ('free','flat2'):
        h=a['stats'][family]['both']['H2']
        faults=' | '.join(display(h['rejection'][k]) for k in ('blackout','occlude','truncate'))
        put(f"""| {label(family)} | {h['references']} | {h['groups']} | {display(h['median_mm'])} | {faults} | {'Yes' if h['passed'] else 'No'} |""")
    put('\nThe median uses supported 3D pose estimates. Fault columns show the fraction declined. No corrupted observation supplies an independent natural negative.\n')
    put('## Availability of different decisions\n')
    put('| Pickup | Admitted / lifts | Groups of seven | ≥2 valid admitted intents | Center blocked with a valid alternative | Interior calls | Valid | Invalid | Unknown | Distinct non-vetoed first commands on valid poses |')
    put('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for family in ('free','flat2'):
        block=d['by_family'][family]
        ms=block['menus']
        t=block['timing']
        values=[label(family),str(block['accepted'])+'/'+str(block['lifted']),len(ms),
                sum(len(g['eligible'])>=2 for g in ms),sum(g['center_blocked'] and bool(g['eligible']) for g in ms),
                *(t[k] for k in ('early','valid','wrong','unknown','distinct'))]
        put('|',' | '.join(map(str,values)),'|')
    put('\nSibling starts have independent camera exposures. These counts tell us which choices were observable and reachable. They cannot establish what any choice would seat. A positive interior call can coexist with an invalid or unknown measured pose. Only the first positive in the recorded window contributes. The isolated PLACE command was never executed.\n')
    put('## Where observations were lost\n')
    for family in ('free','flat2'):
        block=d['by_family'][family]
        put('###',label(family),'\n')
        put('| Decision or stop | Count |\n|---|---:|')
        for k,n in sorted(block['mechanism'].items()):
            put('|',k.replace('_',' '),'|',n,'|')
        put('\n| Reference result | Count |\n|---|---:|')
        for k,n in sorted(block['reference'].items()):
            put('|',k.replace('_',' '),'|',n,'|')
        put(f"""\nThe wrist housing check triggered at both lift and arrival on {block['housing_both']} attempts. Another {block['visible_lift_blocked_later']} had a clear wrist view at lift and reached the housing limit at arrival.\n""")
    data='\n'.join(lines)+'\n'
    path=M/'TABLES.md'
    if path.exists():
        need(path.read_text()==data,'Changed evidence tables')
    else:
        with path.open('x') as f:f.write(data)
    print(sha(path))

if __name__=='__main__':
    main()
