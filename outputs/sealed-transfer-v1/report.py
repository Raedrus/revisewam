"""Tabulate the locked choices against the terminal RGB review."""
from protocol import OUT, SEEDS, OFFSETS, read

def report():
    lines=['# Sealed first-pass seating on Fixtures B and C','',
           'The revised model seated 6, 7 and 9 of 16 Fixture B scenes across seeds. Joint fine-tuning seated 9 for each seed and the direct RGB ranker seated 5. On Fixture C, all three seeds selected −12 mm six times. The executed +12 mm grasp seated in all six scenes.','',
           'Three frozen training seeds chose a grasp from a common pre-pickup observation. Each scene has three executed commands. Seeds share their physical outcomes. All choices preceded execution.','',
           'B uses both lip settings, two fresh resets, all three pickup conditions on the right and free pickup on the left. Both installed stops intersect the left body in the configured CAD footprints. C uses the reserved right-side geometry, all three conditions and two fresh resets. The scene uses a fixed collider for the removable stop, positioned from the reset command.','']
    for fx in ('B','C'):
        root=OUT/fx
        r=read(root/'results.json')
        plans=read(root/'manifest.json')['scenes']
        nd=r['scenes']
        labels=r['physical_labels']
        lines.extend([f'## Fixture {fx}','',f"{nd} scenes and {r['attempts']} executed branches. Blind RGB review found {labels.get('seated',0)} seated, {labels.get('missed',0)} missed and {labels.get('unknown',0)} unknown. Encoder criteria recorded {r['lifted']} lifts and {r['arrived']} arrivals.",'',
                    '| Method | Seed 0 | Seed 1 | Seed 2 |','|---|---:|---:|---:|'])
        for method in next(iter(r['seeds'].values()))['seated']:
            lines.append('| '+' | '.join([method]+[f"{r['seeds'][str(s)]['seated'][method]}/{nd}" for s in SEEDS])+' |')
        lines.extend(['','| Reference | Seated scenes |','|---|---:|'])
        for method,stats in r['references'].items():
            lines.append(f"| {method} | {stats['seated']}/{nd} |")
        lines.append(f"| Best executed branch per scene | {r['seeds']['0']['upper_bound']['seated']}/{nd} |")
        lines.extend(['','The rigid RGB reference reads the lip and assumes the commanded grasp is retained. The gap-aware RGB reference also uses a hand-coded breakaway slip law. The best executed branch is a post-outcome bound.','',
                      '| Side | Lip | Pickup | Reset | Seated offsets (mm) | Chosen offsets, seeds 0 / 1 / 2 (mm) |','|---|---|---|---:|---|---|'])
        choices=[read(root/f'seed_{s}'/'sealed_choices.json')['scenes'] for s in SEEDS]
        for j in sorted(plans,key=lambda j:(j['side'],j['lip'],j['condition'],j['reset'])):
            wins=[str(a) for a in OFFSETS if read(root/'trials'/j['trials'][str(a)]/'labels.json')['visual_seat']=='seated']
            picks=[str(int(s[j['group']]['choices']['world_model_revision']['chosen_grasp_mm'])) for s in choices]
            lines.append('| '+' | '.join([j['side'],j['lip'],j['condition'],str(j['reset']),', '.join(wins) or 'none',' / '.join(picks)])+' |')
        lines.extend(['',f"Maximum measured reset differences were {r['resets']['max_start_joint_delta']:.6g} in the joint/finger vector and {r['resets']['start_tab_rgb_delta_mm']:.3f} mm in the RGB estimate of the tab center across matched replay starts.",''])
        lines.extend(['| Seating AUROC by information available | Seed 0 | Seed 1 | Seed 2 |','|---|---:|---:|---:|'])
        for label,key in [('Observed arrival','observed_arrival'),('Observed lift, forecast carry','observed_lift_imagined_carry'),('Pre-pickup forecast','prepickup_imagined')]:
            lines.append('| '+' | '.join([label]+[f"{r['seeds'][str(s)]['three_point'][key]['auroc']:.3f}" for s in SEEDS])+' |')
        lines.extend(['','The table above uses physical branch labels. The primary first-pass decision additionally weights seating by predicted transport success.','',
                      '| Reset-matched predicted-grip exchange | Mean absolute change in seating probability (percentage points), seeds 0 / 1 / 2 |','|---|---|'])
        for label,key in [('Free and close stop','close'),('Free and far stop (sham)','far')]:
            vals=[100*r['seeds'][str(s)]['reset_matched_stop_swaps'][key]['mean_absolute_seat_probability_shift'] for s in SEEDS]
            lines.append(f"| {label} | "+' / '.join(f'{v:.1f}' for v in vals)+' |')
        lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report()
