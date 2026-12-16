"""Bind the registered renderer's shared clip reader to the current signed study."""
from unittest.mock import patch
import subprocess
import sys
from . import completion_film as film
from .contracts import HERE,ROOT,OUT,digest,hashes,load,publish,verify,check

PIN=film.test.REPORT/'film-reader.json'
FAILED=film.test.REPORT/'first-film-failure.log'
EMPTY=OUT/'completion/logs/empty-film.mp4'


def bind():
    log=OUT/'completion/logs/film.log'
    check(not PIN.exists() and not film.RECEIPT.exists() and not EMPTY.exists()
          and film.native.test.STORE.name=='temporal-validation'
          and film.test.STORE.name=='completion-validation'
          and 'temporal-validation/' in log.read_text() and 'FileNotFoundError' in log.read_text(),
          'Not a missing-source failure')
    video=subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type','-of','csv=p=0',
                                   str(film.FILE)])
    check(video==b'','Already rendered video')
    publish(FAILED,log.read_bytes())
    film.FILE.rename(EMPTY)
    files=[film.AUTH,film.test.RESULT,film.test.SCHEDULE,FAILED,HERE/'completion_film_source.py']
    publish(PIN,dict(sources=hashes(files),empty_output=digest(EMPTY),
        change='Bind the reusable clip reader to completion-validation. All registered slots and rendering settings preserved.'))


def render():
    verify(ROOT,load(PIN)['sources'])
    check(digest(EMPTY)==load(PIN)['empty_output'],'Original export missing')
    with patch.object(film.native,'test',film.test):
        film.render()


if __name__=='__main__':{'bind':bind,'render':render}[sys.argv[1]]()
