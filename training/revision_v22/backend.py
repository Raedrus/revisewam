"""Content-addressed snapshots. This layer has no score, model loader or learning privileges."""
from pathlib import Path
from training.revision_v21.forks import durable
from .registry import sha
from .compatibility import FIELDS,Snapshot
from .contracts import digest,load,check,serial


class Store:
    def __init__(self,path):
        self.path=Path(path)

    def put(self,data):
        check(type(data) is bytes and data,'Empty component')
        key=digest(data)
        file=self.path/'objects'/key
        if not file.exists():durable(file,data)
        check(not file.is_symlink() and file.is_file() and digest(file)==key,'Object damaged')
        return key

    def read(self,key):
        check(sha(key),'Invalid component key')
        file=self.path/'objects'/key
        check(not file.is_symlink() and file.is_file(),'Missing component')
        data=file.read_bytes()
        check(digest(data)==key,'Damaged component')
        return data

    def snapshot(self,parts):
        check(set(parts)==FIELDS,'Declare every component')
        entries={k:self.put(v) for k,v in parts.items()}
        record=Snapshot(tuple(sorted(entries.items())))
        index=self.path/'bundles'/record.identity
        if not index.exists():durable(index,entries)
        return self.verify(record.identity)

    def verify(self,key):
        check(sha(key),'Not a content key')
        index=self.path/'bundles'/key
        check(index.is_file() and not index.is_symlink(),'Unknown snapshot')
        record=Snapshot(tuple(sorted(load(index).items())))
        check(record.identity==key,'Detached snapshot')
        for k,id_ in record.entries:
            self.read(id_)
        return record

    def validate_evidence(self,arm,proof):
        import json
        for name,p in proof.items():
            data=json.loads(self.read(p['receipt']))
            check(data['arm']==arm and data['component']==name and
                  all(p[k]==data[k] for k in ('parent','inputs','target')) and
                  sha(data['evidence']) and self.read(data['evidence']),'Untested component')

    def attach(self,arm,component,parent,inputs,target,evidence):
        receipt=dict(arm=arm,component=component,parent=parent,inputs=inputs,target=target,
                     evidence=self.put(evidence))
        return dict(parent=parent,inputs=inputs,target=target,receipt=self.put(serial(receipt)))
