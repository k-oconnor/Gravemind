"""Optional read-only GPU telemetry."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time

class Telemetry:
    def __init__(self,path,interval,enabled=True):
        self.path,self.interval,self.enabled=Path(path),interval,enabled
        self.stop_event=threading.Event()
        self.thread=None

    def start(self):
        if self.enabled:
            self.thread=threading.Thread(target=self.collect,daemon=True)
            self.thread.start()

    def collect(self):
        while not self.stop_event.is_set():
            row=dict(unix_seconds=time.time())
            try:
                result=subprocess.run(['nvidia-smi','--id=0','--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip())
                fields=[v.strip() for v in result.stdout.strip().split(',')]
                row.update(timestamp=fields[0],device=fields[1],utilization_percent=float(fields[2]),
                           memory_used_mib=float(fields[3]),memory_total_mib=float(fields[4]),
                           power_watts=float(fields[5]),temperature_celsius=float(fields[6]))
            except Exception as error:
                row['error']=str(error)
            with self.path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            self.stop_event.wait(self.interval)

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=12)
