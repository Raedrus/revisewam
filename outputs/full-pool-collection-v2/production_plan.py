"""Relaunch the unchanged condition design after first-reset qualification."""
import plan


def seal():
    qualification = plan.OUT / plan.DIRS["qualification"] / "qualification.json"
    support = plan.read(qualification)
    plan.HOLD_RECIPES = tuple(support["production_prep_recipes"])
    for mode in ("a", "b"):
        root = plan.new_plan(mode, support["production_geometries"] if mode == "b" else None)
        active = plan.read(root / "manifest.json")
        archive = root.with_name(root.name + "-startup-fault")
        prior = plan.read(archive / "manifest.json")
        assert active["count"] == prior["count"]
        assert active["skill_sha256"] == prior["skill_sha256"]
        jobs = [trial for session in plan.read(root / "audit/jobs.json") for trial in session["jobs"]]
        old = [trial for session in plan.read(archive / "audit/jobs.json") for trial in session["jobs"]]
        from collections import Counter
        factor_fields = ("side", "grasp_offset_mm", "stop_condition") if mode == "a" else (
            "side", "grasp_offset_mm", "lip_x_mm", "guide_abs_x_mm")
        distribution = lambda trials: Counter(tuple(j[f] for f in factor_fields) for j in trials)
        assert distribution(jobs) == distribution(old)
        assert {j["trial_id"] for j in jobs}.isdisjoint(j["trial_id"] for j in old)
        assert {tuple(j["reset_jitter"]) for j in jobs}.isdisjoint(tuple(j["reset_jitter"]) for j in old)
        print(root)


if __name__ == "__main__":
    seal()
