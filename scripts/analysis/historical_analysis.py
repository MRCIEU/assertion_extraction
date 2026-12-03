#!/usr/bin/env python3
"""Explicit CPU-only entry points; all research paths supplied by the caller."""
import argparse
import json
from pathlib import Path
from schema_study.legacy.historical_reporting import consolidate, dump, plot, synthetic_gallery, representation_digest
from schema_study.legacy.two_setting_analysis import analysis_rows, evaluate_cell, planned_matrix
from schema_study.legacy.two_setting_statistics import primary_comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['consolidate', 'matrix', 'evaluate', 'plot', 'synthetic-gallery'])
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text()) if args.input else None
    if args.command == 'consolidate':
        result = consolidate(data, args.output)
        result['representation_digest'] = representation_digest(args.output)
    elif args.command == 'matrix':
        dump(args.output, {'cells': planned_matrix(), 'primary_comparisons': primary_comparisons()}); result = {'status': 'unexecuted_matrix_written'}
    elif args.command == 'evaluate':
        # The bundle is private and should stay beside the accepted ledgers.
        rows = analysis_rows(data['references'], data['predictions'], data['candidates'], data['schema'],
            setting=data['setting'], expected_executions=data['expected_executions'], semantic_links=data.get('semantic_links'))
        result = evaluate_cell(data['references'], data['predictions'], data['schema'],
                               run_state=data['run_state'], candidates=data['candidates'])
        dump(args.output, {'analysis_rows': rows, **result}); result = {'status': 'analysis_written'}
    elif args.command == 'plot':
        result = plot(data['rows'], data['spec'], args.output, synthetic=data.get('synthetic', False))
    else:
        result = {'synthetic_figures': len(synthetic_gallery(args.output))}
    print(json.dumps(result))


if __name__ == '__main__':
    main()
