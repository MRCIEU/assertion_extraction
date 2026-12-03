"""Durable CPU-only certainty work-package entry point; no unapproved defaults."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from schema_study.semantics.linguistic_certainty import execute_wave, reconcile, submit_next, validate_package


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['validate', 'submit', 'execute', 'reconcile'])
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--wave', type=int)
    args = parser.parse_args()
    if args.action == 'validate':
        validate_package(json.loads(args.package.read_text()), require_approval=False)
        result = {'status': 'package_prerequisites_verified', 'execution_authorised_by_validation': False}
    elif args.action == 'submit': result = submit_next(args.package)
    elif args.action == 'execute':
        if args.wave is None: parser.error('execute requires --wave')
        result = execute_wave(args.package, args.wave)
    else: result = reconcile(args.package)
    print(json.dumps(result))
    if result.get('status') == 'stopped': raise SystemExit(1)


if __name__ == '__main__': main()
