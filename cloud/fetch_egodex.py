"""Fetches single files from the EgoDex test zip without the other 17 GB.

Reads the zip's index and the wanted members over HTTP range requests.
EgoDex is CC BY-NC-ND (https://github.com/apple/ml-egodex): keep it out of git.
Usage: python cloud/fetch_egodex.py test/TASK/112.hdf5 --out data/
       python cloud/fetch_egodex.py --list cup     # names containing "cup"
"""

import argparse
import io
import os
import pathlib
import shutil
import urllib.request
import zipfile

URL = 'https://ml-site.cdn-apple.com/datasets/egodex/test.zip'


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a URL, one range request per read."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(
                url, method='HEAD')) as response:
            size = response.headers.get('Content-Length')
        if size is None:
            raise OSError(f'{url} gives no Content-Length; cannot seek in it')
        self.size = int(size)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer):
        end = min(self.pos + len(buffer), self.size)
        if end <= self.pos:
            return 0
        request = urllib.request.Request(
            self.url, headers={'Range': f'bytes={self.pos}-{end - 1}'})
        with urllib.request.urlopen(request) as response:
            if response.status != 206:
                raise OSError(f'{self.url} ignored the range request '
                              f'(HTTP {response.status})')
            data = response.read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    """Lists or extracts members of the remote zip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('members', nargs='*', help='paths inside the zip')
    parser.add_argument('--list', metavar='TEXT',
                        help='print member names containing TEXT')
    parser.add_argument('--out', type=pathlib.Path, default='egodex')
    parser.add_argument('--url', default=URL)
    args = parser.parse_args()
    # Large reads: the zip reader asks for small chunks otherwise.
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(args.url),
                                           1 << 22)) as archive:
        if args.list is not None:
            print('\n'.join(n for n in archive.namelist() if args.list in n))
        for name in args.members:
            out = args.out / name
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_suffix('.part')  # No truncated file on a crash.
            with archive.open(name) as src, open(part, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            os.replace(part, out)
            print(f'wrote {out}')


if __name__ == '__main__':
    main()
