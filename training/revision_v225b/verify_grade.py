"""The follow-up sensor close field is named 'created'. Verify the registered scorer verbatim."""
from . import external
from .common import RESULT,SCORE,check,load,serial


def verify():
    value=load(SCORE)
    check(value.pop('created')>load(RESULT)['created'] and
          serial(external.evaluate())==serial(value),'Physical verdict or timing changed')


if __name__=='__main__':verify()
