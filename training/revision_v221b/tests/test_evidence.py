import ast
from pathlib import Path
import pytest
from training.revision_v221 import analysis
from training.revision_v221b import screen as s,readout,media


def test_live_tree_never_imports_grading():
    for source in (s,analysis,readout):
        imports=[n.module for n in ast.walk(ast.parse(Path(source.__file__).read_text())) if isinstance(n,ast.ImportFrom)]
        assert all(not any(k in (name or '') for k in ('terminal','evaluate','independent','release_external'))
                   for name in imports)


def test_video_order_preserves_all_preselected_failures():
    rows=[dict(r,written=0) for r in s.assign(s.load(s.PLAN))]
    selection=s.film(rows)
    timeline,n=media.timeline(rows,selection)
    assert len(timeline)==7 and len({k for part in timeline for k in part['slots']})==14 and n==7*117
    with pytest.raises(ValueError):media.timeline(rows,selection[::-1])


def test_no_fitted_lane():
    book=s.ledger.open_book(s.CYCLE,s.history())
    assert all(a.lane=='route' and a.role=='opportunity_dev' for a in book.slots.values())
    from training.revision_v22.registry import USES
    assert {k for k,roles in USES.items() if s.ROLE in roles}=={'screen'}
