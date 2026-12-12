"""Byte identity, CRC collisions, wrong inputs and overwrite guards."""
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
from checkpoint_delta import create_delta,restore_delta,sha


class CheckpointDelivery(unittest.TestCase):
    def setUp(self):
        parent=Path(__file__).resolve().parents[1]/'runs/checkpoint_delivery_tests';parent.mkdir(exist_ok=True)
        self.folder=tempfile.TemporaryDirectory(dir=parent);self.root=Path(self.folder.name)
        assert self.root.resolve().is_relative_to(parent.resolve());self.addCleanup(self.folder.cleanup)
        self.base=self.root/'base.pt';self.target=self.root/'target.pt';self.head=self.root/'head.pt';self.package=self.root/'delta.zip'
        for file,values in [(self.base,[b'common '*100,b'old value']), (self.target,[b'common '*100,b'new value'])]:
            with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_STORED) as z:
                for i,data in enumerate(values):z.writestr(f'{file.stem}/data/{i}',data)
        self.head.write_bytes(b'exact alternate head bytes')

    def identities(self):
        return dict(base_sha256=sha(self.base),target_sha256=sha(self.target),head_sha256=sha(self.head))

    def build(self):return create_delta(self.base,self.target,self.head,self.package,self.identities())

    def test_restores_full_headers_payloads_and_tail(self):
        built=self.build();self.assertGreater(built['reused_payload_bytes'],0)
        result=restore_delta(self.base,self.package,self.root/'restored',self.identities(),built['package_sha256'])
        self.assertTrue(result['all_passed']);self.assertEqual((self.root/'restored/best.pt').read_bytes(),self.target.read_bytes())
        self.assertEqual((self.root/'restored/native_path_best.pt').read_bytes(),self.head.read_bytes())

    def test_wrong_base_fails_before_outputs(self):
        built=self.build();wrong=self.root/'wrong.pt';wrong.write_bytes(self.base.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'base checkpoint'):restore_delta(wrong,self.package,self.root/'restored',self.identities(),built['package_sha256'])
        self.assertFalse((self.root/'restored').exists())

    def test_modified_package_fails(self):
        built=self.build();data=bytearray(self.package.read_bytes());data[20]^=1;self.package.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'package SHA256'):restore_delta(self.base,self.package,self.root/'restored',self.identities(),built['package_sha256'])

    def test_existing_output_is_preserved(self):
        built=self.build();out=self.root/'restored';out.mkdir();marker=out/'best.pt';marker.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):restore_delta(self.base,self.package,out,self.identities(),built['package_sha256'])
        self.assertEqual(marker.read_bytes(),b'keep')

    def test_crc_match_without_sha_match_is_not_reused(self):
        for file,value in [(self.base,b'A'*64),(self.target,b'B'*64)]:
            with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_STORED) as z:z.writestr('data/0',value)
        with zipfile.ZipFile(self.target) as z:crc=z.infolist()[0].CRC
        data=bytearray(self.base.read_bytes());central=data.index(b'PK\x01\x02');struct.pack_into('<I',data,central+16,crc);struct.pack_into('<I',data,14,crc);self.base.write_bytes(data)
        built=self.build();self.assertEqual(built['reused_payload_bytes'],0)
        restore_delta(self.base,self.package,self.root/'restored',self.identities(),built['package_sha256'])
        self.assertEqual((self.root/'restored/best.pt').read_bytes(),self.target.read_bytes())


if __name__=='__main__':unittest.main()
