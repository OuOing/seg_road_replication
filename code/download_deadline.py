"""A hard deadline for an isolated acquisition process with blocked I/O threads."""
import json
import os
from pathlib import Path
import threading


def arm_download_deadline(folder,phase,seconds,records):
    def expire():
        try:
            destination=Path(folder)/(phase+'_failure.json');temporary=destination.with_suffix('.tmp')
            temporary.write_text(json.dumps({'phase':phase,'status':'hard_deadline_exceeded','budget_seconds':seconds,
                'verified_records':records(),'reason':'Acquisition process exceeded its budget, including response-open stalls'},indent=2))
            temporary.replace(destination)
        except Exception as error:
            try:os.write(2,f'Deadline failure record unavailable: {type(error).__name__}\n'.encode())
            except OSError:pass
        finally:
            os._exit(124)
    timer=threading.Timer(seconds,expire);timer.daemon=True;timer.start();return timer
