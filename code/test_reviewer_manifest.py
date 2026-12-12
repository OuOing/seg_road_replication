"""Corrupted, missing or escaping artifacts must fail before score replay."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from reviewer_manifest import artifact_path, verify


class ArtifactIntegrity(unittest.TestCase):
    def setUp(self):
        parent=Path(__file__).resolve().parents[1]/'runs/reviewer_manifest_tests';parent.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=parent);self.root=Path(self.temporary.name)
        assert self.root.resolve().is_relative_to(parent.resolve())
        self.addCleanup(self.temporary.cleanup)
        data=b'fixed score bytes\n';(self.root/'scores.csv').write_bytes(data)
        blob=b'blob '+str(len(data)).encode()+b'\0'+data
        entry={'path':'scores.csv','bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'git_blob_sha1':hashlib.sha1(blob).hexdigest()}
        (self.root/'manifest.json').write_text(json.dumps({'source_commit':'f'*40,'files':[entry]}))

    def test_git_bytes_pass(self):
        self.assertTrue(verify(self.root)['all_passed'])

    def test_modified_score_fails(self):
        (self.root/'scores.csv').write_bytes(b'fixed sc0re bytes\n')
        with self.assertRaisesRegex(ValueError,'bytes differ'):verify(self.root)

    def test_missing_asset_fails(self):
        (self.root/'scores.csv').unlink()
        with self.assertRaisesRegex(ValueError,'Missing'):verify(self.root)

    def test_wrong_git_blob_fails_even_when_file_sha256_matches(self):
        path=self.root/'manifest.json';manifest=json.loads(path.read_text())
        manifest['files'][0]['git_blob_sha1']='0'*40
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'Git blob identity differs'):verify(self.root)

    def test_local_or_escaping_paths_fail(self):
        for path in ('../data/a','.','/absolute','C:/outside','data/private.npz','runs/cache','code\\other.py'):
            with self.subTest(path=path),self.assertRaises(ValueError):artifact_path(self.root,path)


if __name__=='__main__':unittest.main()
