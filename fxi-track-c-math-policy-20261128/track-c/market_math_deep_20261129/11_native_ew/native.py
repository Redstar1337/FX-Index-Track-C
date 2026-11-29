"""Run three isolated engine processes with a per-prefix runtime guard."""

from concurrent.futures import ThreadPoolExecutor
import json
from queue import Empty, Queue
import subprocess
import sys
from threading import Lock, Thread
from time import perf_counter

import pre as p


def read_lines(name):
    with (p.ROOT/name).open("rb") as f:
        return [json.loads(line) for line in f if line.strip()]


class Child:
    def __init__(self):
        self.pipe=None
        self.inbox=None

    def open(self):
        self.inbox=Queue()
        self.pipe=subprocess.Popen([sys.executable,"-B",str(p.ROOT/"worker.py")],stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,bufsize=0)
        Thread(target=self.collect,args=(self.pipe.stdout,self.inbox),daemon=True).start()

    @staticmethod
    def collect(source,destination):
        for line in iter(source.readline,b""):
            destination.put(line)
        destination.put(None)

    def close(self):
        if self.pipe is None:
            return
        try:
            self.pipe.stdin.close()
            try:
                self.pipe.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.pipe.kill()
                self.pipe.wait(timeout=5)
        finally:
            self.pipe.stdout.close()
            self.pipe=None

    def run(self,job):
        started=perf_counter()
        identity={k:job[k] for k in ("key","kind","phase","input_sha256")}
        try:
            if self.pipe is None:
                self.open()
            self.pipe.stdin.write(p.canonical(job)+b"\n")
            self.pipe.stdin.flush()
            response=self.inbox.get(timeout=60)
            if response is None:
                raise BrokenPipeError("Native process closed the stream")
            row=json.loads(response)
            assert all(row[k]==v for k,v in identity.items()),(job["key"],row.get("key"))
            return {**row,"observed_wall_sec":perf_counter()-started}
        except Empty:
            self.pipe.kill()
            self.close()
            return {**identity,"status":"timeout","observed_wall_sec":perf_counter()-started}
        except (BrokenPipeError,OSError,ValueError,AssertionError) as exc:
            self.close()
            return {**identity,"status":"error","error":str(exc),"observed_wall_sec":perf_counter()-started}


def execute(inputs,output):
    jobs=read_lines(inputs)
    counts={}
    for phase in ("fit","gate","forward"):
        for j in jobs:
            if j["phase"]==phase and j["kind"]=="primary":
                j["record_full"]=True
                break
    lock=Lock()
    with (p.ROOT/output).open("xb") as target, ThreadPoolExecutor(max_workers=3) as pool:
        def shard(records):
            worker=Child()
            try:
                for i in records:
                    result=worker.run(i)
                    with lock:
                        target.write(p.canonical(result)+b"\n")
                        target.flush()
                        status=result["status"]
                        counts[status]=counts.get(status,0)+1
                        n=sum(counts.values())
                        if n%100==0 or n==len(jobs):
                            print(f"native completed {n}/{len(jobs)} {counts}",flush=True)
            finally:
                worker.close()
        pending=[pool.submit(shard,jobs[i::3]) for i in range(3)]
        for f in pending:
            f.result()
    assert sum(counts.values())==len(jobs)
    return counts


def primary():
    p.verify("INPUT_LOCK.json")
    counts=execute("PREFIXES.jsonl","NATIVE_RESULTS.jsonl")
    p.seal("NATIVE_LOCK.json",["INPUT_LOCK.json","NATIVE_RESULTS.jsonl"],
           native_result_counts=counts,forward_targets_joined=0,threads_per_child=1,max_children=3)


def appended():
    p.verify("APPEND_INPUT_LOCK.json")
    counts=execute("APPEND_PREFIXES.jsonl","APPEND_RESULTS.jsonl")
    p.seal("APPEND_RESULT_LOCK.json",["APPEND_INPUT_LOCK.json","APPEND_RESULTS.jsonl"],
           result_counts=counts,max_children=3)


if __name__=="__main__":
    {"primary":primary,"append":appended}[sys.argv[1]]()
