"""Bounded acquisition of explicitly selected public classification metadata.

No concept identifiers, API lookups, model endpoints or implicit downloads.
Resource licences and version metadata belong in the external manifest.
"""
from __future__ import annotations
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def fetch_resource(record: dict, root: Path) -> dict:
    from schema_study.preservation.asset_recovery import relative, no_symlinks
    url = record['url']
    parts = urlsplit(url)
    if parts.scheme != 'https' or parts.username or parts.password or parts.query:
        raise ValueError('Use a public HTTPS file URL without query parameters or credentials')
    limit = record['max_bytes']
    if type(limit) is not int or limit <= 0 or not record.get('licence'):
        raise ValueError('An explicit byte limit and licence statement are required')
    destination = no_symlinks(root / relative(record['file']))
    if destination.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError('Resource data must remain outside the code checkout')
    if destination.exists():
        raise FileExistsError('Resource destination already exists; verify and reuse explicitly')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    with urlopen(Request(url, headers={'User-Agent':'schema-study-resource-audit'}), timeout=60) as response:
        if urlsplit(response.url).scheme != 'https':
            raise ValueError('Refusing a non-HTTPS redirect')
        length = response.headers.get('Content-Length')
        if length and int(length) > limit:
            raise ValueError('Public resource exceeds the reviewed byte limit')
        size = 0
        with partial.open('xb') as output:
            while True:
                block = response.read(min(1048576, limit-size+1))
                if not block:
                    break
                size += len(block)
                if size > limit:
                    raise ValueError('Streaming resource exceeds the reviewed byte limit')
                output.write(block)
        # Hard-link publication cannot overwrite a concurrently created target.
        os.link(partial, destination)
        partial.unlink()
        return {**record, 'download_bytes':size, 'final_url':response.url,
                'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),
                'last_modified':response.headers.get('Last-Modified'),
                'etag':response.headers.get('ETag')}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    records=json.loads(args.manifest.read_text())['resources']
    if not args.execute:
        print(json.dumps({'mode':'dry_run','resources':records},indent=2));return 0
    args.output.mkdir(parents=True,exist_ok=False)
    receipts=[]
    for record in records:
        receipt=fetch_resource(record,args.output);receipts.append(receipt)
        (args.output/'download_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
    print('Public metadata acquisition complete; receipts stored with the resources.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
