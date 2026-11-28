#!/usr/bin/env python3
"""Download the public expression matrices and verify their SHA-256 digests."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

FILES = {
    'tcga_luad_filtered.csv': ('524677f50b7962a087d4abe550dc2a780a6fc0a2ba9332393d726d8ac388b164', 98762426),
    'tcga_coad_filtered.csv': ('c3cee8b9b038b70e65a2961077d267e61e0a56cf8197113b5b07005464e2423b', 84070547),
}
BASE = 'https://media.githubusercontent.com/media/samyajoypal/dmm_inference/8352e014ff0bc9b3d90165322c9244e7883dd8e7/real_data/'


def download(destination):
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    for name, (expected, size) in FILES.items():
        target = destination/name
        if target.exists():
            h=hashlib.sha256()
            with target.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            if target.stat().st_size==size and h.hexdigest()==expected:
                print(name,'already verified');continue
            raise ValueError('Existing file differs; refusing to overwrite '+str(target))
        temporary=destination/(name+'.part')
        if temporary.exists():
            raise FileExistsError('Existing partial download retained: '+str(temporary))
        try:
            h=hashlib.sha256(); length=0
            with urllib.request.urlopen(BASE+name,timeout=120) as response, temporary.open('xb') as stream:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    stream.write(block);h.update(block);length+=len(block)
            if h.hexdigest()!=expected or length!=size:raise ValueError('Download fingerprint mismatch: '+name)
            # Exclusive creation avoids replacing an intervening file.
            target.hardlink_to(temporary);temporary.unlink()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        print(name,'verified',length,'bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='data/downloads');a=p.parse_args();download(a.output)
