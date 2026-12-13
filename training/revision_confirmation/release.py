"""Fail closed to the incumbent without a complete audited decision."""
from .protocol import RUN,ROOT,BUNDLE,REPORT,CANDIDATE,read,digest,verify,require


def default_mode():
    if not (RUN/"closed.json").exists():
        return "v3"
    manifest=read(RUN/"closed.json")
    if not manifest["promoted"]:
        return "v3"
    verify(ROOT,manifest["files"])
    require(manifest["default"]==CANDIDATE and manifest["bundle"]==digest(BUNDLE/"runtime.json")
        and read(REPORT/"independent.json")["pass"] and read(REPORT/"integrity.json")["pass"],
        "Invalid release receipt")
    verify(BUNDLE,read(BUNDLE/"seal.json"))
    return "candidate"
