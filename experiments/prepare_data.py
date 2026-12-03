"""Verify the source archive and prepare the original training NumPy cache."""
import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = ('https://raw.githubusercontent.com/zcakhaa/'
       'DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/'
       'master/data/data.zip')
SHA256 = '7a5564290a504bdc104dccaf44aa6c0b3857bf1db6b0517b9b88577c2def3e5f'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true',
                        help='Download the author-distributed archive if missing.')
    args = parser.parse_args()
    folder = ROOT/'data'
    folder.mkdir(exist_ok=True)
    archive = folder/'data.zip'
    if not archive.exists():
        if not args.download:
            raise SystemExit('Place data.zip in data/, or pass --download.')
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit('Archive hash differs from the recorded source; stop and investigate.')
    target = folder/'train.npy'
    if not target.exists():
        name = 'Train_Dst_NoAuction_DecPre_CF_7.txt'
        with zipfile.ZipFile(archive) as z, z.open(name) as handle:
            a = np.loadtxt(handle, dtype=np.float32)
        assert a.shape == (149, 254750) and np.isfinite(a).all()
        np.save(target, a)
    print('Archive verified; training cache ready.')


if __name__ == '__main__':
    main()
