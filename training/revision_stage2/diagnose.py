"""Post-execution diagnostics for complete development panels (§§9,10,17).

The experimental unit is the reset. Seeds and student arms reuse the same
executions. A partial seat counts as a miss. A signed margin compares the
highest seated score with the highest non-seated score on a mixed panel.
"""
from collections import Counter, defaultdict
import math
from statistics import fmean

COMMANDS = (-12, 12, 32)
SEEDS = ("0", "1", "2")
ARMS = ("structured", "direct", "direct_aux", "incumbent")
FORECASTS = ("structured", "incumbent")
MODES = ("seat", "weighted")
FIXED = {f"fixed_{mm}": mm for mm in COMMANDS}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(v, size=3):
    _require(isinstance(v, list) and len(v) == size and
             all(type(x) in (float, int) and math.isfinite(x) for x in v), "Invalid score vector")
    return v


def _check_scores(scores, transport, needs_code):
    _require(scores["commands_mm"] == list(COMMANDS), "Command panel mismatch")
    if needs_code:
        code = scores["code"]
        _require(isinstance(code, list) and len(code) == 3, "Missing action code")
        for row in code:
            _vector(row, 4)
    _require(_vector(scores["transport"]) == transport, "Transport mismatch")
    if "lift" in scores or "arrival" in scores:
        for a, b, t in zip(_vector(scores["lift"]), _vector(scores["arrival"]), transport):
            _require(0 <= a <= 1 and 0 <= b <= 1 and math.isclose(a*b, t, rel_tol=1e-7, abs_tol=1e-8),
                     "Inconsistent transport factors")
    _require(set(scores["choices"]) == set(MODES), "Incomplete choices")
    for mode in MODES:
        values = _vector(scores[mode])
        _require(all(0 <= p <= 1 for p in values + transport), "Score outside unit interval")
        winner = COMMANDS[values.index(max(values))]
        _require(scores["choices"][mode] == winner, "Inconsistent winner or tie break")
    for logit, t, p, weighted in zip(_vector(scores["logits"]), transport, scores["seat"], scores["weighted"]):
        z = math.exp(-abs(logit))
        expected = 1/(1+z) if logit >= 0 else z/(1+z)
        # The archived ranker computes both sigmoid and product in float32.
        _require(math.isclose(p, expected, rel_tol=2e-7, abs_tol=1e-7) and
                 math.isclose(weighted, p*t, rel_tol=1e-7, abs_tol=1e-8), "Inconsistent score arithmetic")


def _validate(rows):
    _require(isinstance(rows, list) and rows, "Empty panel")
    scenes, trials = set(), set()
    refs = set(rows[0]["references"]) - {"gap_rgb_mm"}
    _require({"rigid", "gap_aware"} <= refs and not refs.intersection(FIXED), "Invalid RGB references")
    for row in rows:
        sid = row["scene_id"]
        _require(isinstance(sid, str) and sid and sid not in scenes, "Missing or duplicate scene")
        scenes.add(sid)
        _require(type(row["reset"]) is int and row["session_id"], "Missing block identity")
        _require(set(row["branches"]) == set(map(str, COMMANDS)), "Incomplete branches")
        _require(len(row["outcomes"]) == len(row["status"]) == 3, "Incomplete outcomes")
        for mm, outcome, status in zip(COMMANDS, row["outcomes"], row["status"]):
            tid = row["branches"][str(mm)]
            _require(isinstance(tid, str) and tid and tid not in trials, "Missing or duplicate execution")
            trials.add(tid)
            _require(outcome.get("trial_id", tid) == tid and outcome.get("command", mm) == mm,
                     "Outcome identity mismatch")
            _require(status in ("seated", "partial_seat", "failed") and
                     all(type(outcome[k]) is bool for k in ("lifted", "arrived"))
                     and (not outcome["arrived"] or outcome["lifted"]), "Invalid outcome")
        gap = row["references"].get("gap_rgb_mm")
        _require(gap is None or (type(gap) in (float, int) and math.isfinite(gap)), "Invalid RGB gap")
        _require(set(row["references"]) - {"gap_rgb_mm"} == refs
                 and all(row["references"][k] in COMMANDS for k in refs),
                 "Invalid reference choice")
        complete = all(o["arrived"] for o in row["outcomes"])
        _require(set(row["seeds"]) == set(SEEDS) and
                 set(row["observed"]) == (set(SEEDS) if complete else set()), "Incomplete seeds or observation")
        for seed in SEEDS:
            arms = row["seeds"][seed]
            _require(set(arms) == set(ARMS), "Incomplete model arms")
            transport = arms["structured"]["transport"]
            for name in ARMS:
                _check_scores(arms[name], transport, name in FORECASTS)
                _require(all(arms[name].get(k) == arms["structured"].get(k) for k in ("lift", "arrival")),
                         "Mismatched transport factors")
            if complete:
                _check_scores(row["observed"][seed], transport, True)


def _mean(values):
    return fmean(values) if values else None


def _choice(mm, y):
    seated = y[COMMANDS.index(mm)]
    return dict(choice_mm=mm, success=seated, regret=max(y)-seated)


def _ranking(scores, mode, y):
    values = scores[mode]
    mm = scores["choices"][mode]
    result = _choice(mm, y)
    yes = [v for v, label in zip(values, y) if label]
    no = [v for v, label in zip(values, y) if not label]
    return dict(**result, scores=values, selected_score=max(values),
                signed_margin=max(yes)-max(no) if yes and no else None,
                squared_errors=[(v-label)**2 for v, label in zip(values, y)])


def _incident(forecast, observed, y):
    choice = forecast["choices"]["weighted"]
    substitute = observed["choices"]["weighted"]
    before, after = y[COMMANDS.index(choice)], y[COMMANDS.index(substitute)]
    kind = ("coverage_incident" if not any(y) else
            "rescue" if after > before else "harm" if after < before else
            "persistent_miss" if not after else "retained_success")
    actions = [dict(command_mm=mm, code_l2=math.dist(pred, actual),
                    observed_scorer_error=(p-label)**2)
               for mm, pred, actual, p, label in zip(COMMANDS, forecast["code"], observed["code"],
                                                     observed["seat"], y)]
    return dict(forecast_mm=choice, observed_mm=substitute, d_sub=after-before, kind=kind, actions=actions)


def _scene(row):
    scene = {k: row[k] for k in ("scene_id", "session_id", "reset", "side", "lip", "pickup_condition",
                                 "branches", "status")}
    y = [int(s == "seated") for s in row["status"]]
    scene.update(labels=y, opportunity=bool(max(y)), all_arrived=all(o["arrived"] for o in row["outcomes"]),
                 transport_flags=[{k: o[k] for k in ("lifted", "arrived")} for o in row["outcomes"]],
                 gap_rgb_mm=row["references"].get("gap_rgb_mm"),
                 references={k: _choice(mm, y) for k, mm in (FIXED | row["references"]).items()
                             if k != "gap_rgb_mm"}, seeds={})
    for seed in SEEDS:
        arms = row["seeds"][seed]
        obs = row["observed"].get(seed)
        entry = dict(transport=arms["structured"]["transport"],
                     observed={mode: _ranking(obs, mode, y) for mode in MODES} if obs else None)
        for arm in ARMS:
            scores = arms[arm]
            entry[arm] = {mode: _ranking(scores, mode, y) for mode in MODES}
            if arm in FORECASTS:
                entry[arm]["substitution"] = _incident(scores, obs, y) if obs else None
        scene["seeds"][seed] = entry
    return scene


def _performance(choices):
    successes = sum(c["success"] for c in choices)
    return dict(n=len(choices), successes=successes, success_rate=successes/len(choices),
                regret=fmean(c["regret"] for c in choices), regret_count=sum(c["regret"] for c in choices))


def _accuracy(scenes, choices):
    errors = [(label, scene["opportunity"], error) for scene, c in zip(scenes, choices)
              for label, error in zip(scene["labels"], c["squared_errors"])]
    margins = [c["signed_margin"] for c in choices if c["signed_margin"] is not None]
    return dict(**_performance(choices), branches=len(errors), brier=fmean(e for _, _, e in errors),
                positive_brier=_mean([e for y, _, e in errors if y]),
                negative_brier=_mean([e for y, _, e in errors if not y]),
                failed_brier=_mean([e for _, possible, e in errors if not possible]),
                selected_brier=fmean((c["selected_score"]-c["success"])**2 for c in choices),
                selected_mean_score=fmean(c["selected_score"] for c in choices),
                mixed_panels=len(margins), mean_signed_margin=_mean(margins))


def _substitutions(scenes, seed, arm):
    rows = [s["seeds"][seed][arm]["substitution"] for s in scenes if s["all_arrived"]]
    kinds = Counter(r["kind"] for r in rows)
    return dict(n=len(rows), excluded_incomplete=len(scenes)-len(rows),
                opportunities=len(rows)-kinds["coverage_incident"], coverage_incidents=kinds["coverage_incident"],
                rescues=kinds["rescue"], harms=kinds["harm"], persistent_misses=kinds["persistent_miss"],
                retained_successes=kinds["retained_success"], mean_d_sub=_mean([r["d_sub"] for r in rows]),
                mean_code_l2=_mean([a["code_l2"] for r in rows for a in r["actions"]]),
                observed_scorer_brier=_mean([a["observed_scorer_error"] for r in rows for a in r["actions"]]))


def _paired(scenes, comparator, mode):
    seeds = {}
    for seed in SEEDS:
        groups = defaultdict(list)
        counts = Counter()
        for scene in scenes:
            models = scene["seeds"][seed]
            diff = models["structured"][mode]["success"] - models[comparator][mode]["success"]
            groups[str(scene["reset"])].append(diff)
            counts[diff] += 1
        blocks = {b: fmean(v) for b, v in groups.items()}
        seeds[seed] = dict(wins=counts[1], losses=counts[-1], ties=counts[0], unresolved=0,
                           blocks=blocks, delta=fmean(blocks.values()))
    averaged = {b: fmean(s["blocks"][b] for s in seeds.values()) for b in seeds["0"]["blocks"]}
    return dict(seeds=seeds, blocks=averaged, delta=fmean(averaged.values()))


def diagnose(rows: list[dict]) -> dict:
    """Validate the entire panel before counting a single outcome."""
    try:
        _validate(rows)
        scenes = [_scene(row) for row in rows]
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed panel: {exc}") from exc
    opportunities = [s["scene_id"] for s in scenes if s["opportunity"]]
    failed = [s["scene_id"] for s in scenes if not s["opportunity"]]
    statuses = Counter(v for s in scenes for v in s["status"])
    counts = dict(scenes=len(scenes), executions=3*len(scenes), blocks=len({s["reset"] for s in scenes}),
                  conditions_by_block=dict(Counter(str(s["reset"]) for s in scenes)),
                  opportunities=len(opportunities), opportunity_rate=len(opportunities)/len(scenes),
                  all_failed=len(failed), all_arrived=sum(s["all_arrived"] for s in scenes),
                  lifted=sum(o["lifted"] for s in scenes for o in s["transport_flags"]),
                  arrived=sum(o["arrived"] for s in scenes for o in s["transport_flags"]),
                  **{k: statuses[k] for k in ("seated", "partial_seat", "failed")})
    references = {name: _performance([s["references"][name] for s in scenes])
                  for name in scenes[0]["references"]}
    seeds = {}
    warnings = []
    for seed in SEEDS:
        seeds[seed] = {}
        for arm in ARMS:
            entries = [s["seeds"][seed][arm] for s in scenes]
            summary = {mode: _accuracy(scenes, [e[mode] for e in entries]) for mode in MODES}
            if arm in FORECASTS:
                summary["substitution"] = _substitutions(scenes, seed, arm)
            seeds[seed][arm] = summary
            for scene, entry in zip(scenes, entries):
                if not scene["opportunity"]:
                    maximum = entry["weighted"]["selected_score"]
                    warnings.append(dict(scene_id=scene["scene_id"], seed=seed, arm=arm,
                                         max_weighted=maximum, warning_score=1-maximum))
    paired = {other: {mode: _paired(scenes, other, mode) for mode in MODES}
              for other in ("direct", "direct_aux")}
    report = dict(counts=counts, opportunities=opportunities, all_failed=failed, warnings=warnings,
                  references=references, seeds=seeds, paired=paired, scenes=scenes)
    return report
