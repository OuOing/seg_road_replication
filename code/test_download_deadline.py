import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class HardDownloadDeadlineTest(unittest.TestCase):
    def test_blocked_worker_cannot_hold_process_after_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source="import sys,threading;from concurrent.futures import ThreadPoolExecutor;sys.path.insert(0,'code');from download_deadline import arm_download_deadline;arm_download_deadline(sys.argv[1],'probe',.15,lambda:[]);pool=ThreadPoolExecutor(max_workers=1);pool.submit(threading.Event().wait,60);pool.shutdown(wait=True)"
            process=subprocess.run([sys.executable,'-c',source,tmp],timeout=5,capture_output=True)
            self.assertEqual(process.returncode,124)
            report=json.loads((Path(tmp)/'probe_failure.json').read_text())
            self.assertEqual(report['status'],'hard_deadline_exceeded');self.assertEqual(report['verified_records'],[])


if __name__=='__main__':unittest.main()
