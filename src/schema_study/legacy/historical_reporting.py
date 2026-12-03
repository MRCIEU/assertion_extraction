"""Provenance-checked reuse and explicit missing-data plotting, CPU only."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows; preserve unavailable state explicitly')
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def markdown_tables(text):
    """Extract existing aggregate tables without recalculating research measures."""
    section, current, output = '', [], []
    def flush():
        if current:
            if len(current) < 2:
                raise ValueError('Malformed accepted Markdown table')
            header = [x.strip() for x in current[0].strip('|').split('|')]
            rows, repairs = [], []
            native_types = {'CellLine', 'ChemicalEntity', 'DiseaseOrPhenotypicFeature',
                            'GeneOrGeneProduct', 'OrganismTaxon', 'SequenceVariant', 'unavailable'}
            for line in current[2:]:
                cells = [x.strip() for x in line.strip('|').split('|')]
                if len(cells) == len(header)+1 and 'native_pair' in header:
                    index = header.index('native_pair')
                    if cells[index] in native_types and cells[index+1] in native_types:
                        cells[index:index+2] = [cells[index]+'|'+cells[index+1]]
                        repairs.append('escaped_literal_native_pair_pipe_for_presentation')
                if len(cells) != len(header):
                    raise ValueError('Malformed accepted Markdown row')
                rows.append(dict(zip(header, cells)))
            rendered = [current[0], current[1]]
            rendered += ['| '+' | '.join(str(row[k]).replace('|', '\\|') for k in header)+' |' for row in rows]
            output.append({'section': section, 'rows': rows, 'markdown': '\n'.join(rendered),
                           'presentation_repairs': sorted(set(repairs))})
            current.clear()
    lines = text.splitlines()+['']
    def divider(line):
        cells = [x.strip() for x in line.strip('|').split('|')]
        return line.startswith('|') and all('-' in x and set(x) <= set('-: ') for x in cells)
    for index, line in enumerate(lines):
        if line.startswith('|'):
            # Accepted reports can concatenate tables without a blank line.
            # A new header followed by a separator starts a new table.
            if current and index+1 < len(lines) and divider(lines[index+1]):
                flush()
            current.append(line)
        else:
            flush()
            if line.startswith('#'):
                section = line
    return output


def consolidate(spec, output):
    """Only external private configuration supplies artifact identities and paths.

    Every copied artifact must be covered by a digest-verified accepted manifest.
    Source files are never edited. Destinations must not already exist.
    """
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new output directory; accepted outputs are immutable')
    output.mkdir(parents=True)
    ledger, selected = [], {}
    for source in spec['sources']:
        root, manifest = Path(source['root']), Path(source['manifest'])
        if sha256(manifest) != source['manifest_sha256']:
            raise ValueError('Accepted manifest digest mismatch: '+source['stage'])
        data = json.loads(manifest.read_text())
        files = data[source['files_key']]
        for item in source['assets']:
            key, destination = item['key'], item['destination']
            src, dest = root/key, output/destination
            if Path(key).is_absolute() or '..' in Path(key).parts or Path(destination).is_absolute() or '..' in Path(destination).parts:
                raise ValueError('Relative non-traversing paths required')
            if dest.exists():
                raise ValueError('Duplicate destination')
            if not isinstance(files.get(key), str) or sha256(src) != files[key]:
                raise ValueError('Accepted source digest mismatch: '+source['stage'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            if sha256(dest) != files[key]:
                raise ValueError('Copy integrity failure')
            record = dict(stage=source['stage'], role=source['role'], source=str(src),
                          accepted_manifest=str(manifest), accepted_manifest_sha256=source['manifest_sha256'],
                          accepted_commit=source.get('commit'), destination=destination, sha256=files[key])
            ledger.append(record)
            if item.get('use'):
                if item['use'] in selected:
                    raise ValueError('Duplicate scientific role')
                selected[item['use']] = dest
    schema = json.loads(selected['current_schema'].read_text())
    summary = []
    for kind, levels in (('entity', schema['levels']), ('predicate', schema['predicate_levels'])):
        for level in levels:
            summary.append(dict(kind=kind, level=level['level_id'], categories=len(level['categories']),
                                local_cut=json.dumps(level.get('local_cut'), sort_keys=True)))
    write_csv(output/'current_category_counts_and_cuts.csv', summary)
    tables = markdown_tables(selected['integrated_report'].read_text())
    science_tables = [t for t in tables if t['section'].startswith(('## 2.', '## 3.'))]
    if not science_tables:
        raise ValueError('Accepted integrated science tables not found')
    extracted = []
    for i, table in enumerate(science_tables, 1):
        name = 'integrated_science_table_%02d.csv' % i
        write_csv(output/name, table['rows'])
        extracted.append(dict(file=name, source=str(selected['integrated_report']), section=table['section'],
                              transformation='accepted_table_cells_without_numeric_recalculation',
                              presentation_repairs=table['presentation_repairs']))
    dump(output/'SOURCE_REUSE.PRIVATE.json', {'accepted_assets': ledger, 'extracted_tables': extracted,
          'schema_id': schema['schema_id'], 'recalculated_historical_analyses': False,
          'count_transformation': 'count_frozen_permitted_categories_and_copy_local_cuts',
          'historical_results_in_formal_matrix': False})
    return {'output': str(output), 'reused_assets': len(ledger), 'extracted_tables': len(extracted)}


def plot(rows, spec, output, *, synthetic=False):
    """Shared style for preaggregated tables. Null values remain visibly unavailable.

    Callers filter to one scientific target, corpus, setting and measurement role
    before plotting. Heatmaps reject duplicate cells rather than averaging them.
    """
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
    kind = spec['kind']
    fig, ax = plt.subplots(figsize=spec.get('figsize', [6.4, 4.2]))
    omitted = 0
    if kind == 'heatmap':
        xs, ys = spec['x_order'], spec['y_order']
        data, seen = np.full((len(ys), len(xs)), np.nan), set()
        for r in rows:
            key = (r[spec['x']], r[spec['y']])
            if key in seen or key[0] not in xs or key[1] not in ys:
                plt.close(fig); raise ValueError('Duplicate or out-of-domain heatmap cell')
            seen.add(key)
            value = r[spec['value']]
            if value is not None:
                data[ys.index(key[1]), xs.index(key[0])] = value
        cmap = plt.get_cmap('RdBu_r' if spec.get('difference') else 'viridis').copy()
        cmap.set_bad('#e6e6e6')
        im = ax.imshow(np.ma.masked_invalid(data), vmin=spec.get('vmin', -1 if spec.get('difference') else 0),
                       vmax=spec.get('vmax', 1), cmap=cmap, aspect='auto')
        fig.colorbar(im, ax=ax, label=spec.get('value_label', spec['value']))
        ax.set_xticks(range(len(xs)), xs); ax.set_yticks(range(len(ys)), ys)
        for yi in range(len(ys)):
            for xi in range(len(xs)):
                value = data[yi, xi]
                color = 'black' if np.isnan(value) or spec.get('difference') or value >= .6 else 'white'
                ax.text(xi, yi, 'NA' if np.isnan(value) else f'{value:.2f}', ha='center', va='center', fontsize=7, color=color)
        omitted = int(np.isnan(data).sum())
    elif kind in ('scatter', 'lines', 'bars'):
        groups = sorted({str(r.get(spec.get('group'), 'all')) for r in rows})
        for gi, group in enumerate(groups):
            subset = [r for r in rows if str(r.get(spec.get('group'), 'all')) == group]
            available = [r for r in subset if r[spec['x']] is not None and r[spec['y']] is not None]
            omitted += len(subset)-len(available)
            x, y = [r[spec['x']] for r in available], [r[spec['y']] for r in available]
            if kind == 'scatter': ax.scatter(x, y, label=group, s=27, alpha=.85)
            elif kind == 'lines':
                # NaNs break lines at unavailable observations; never bridge gaps.
                ordered = sorted(subset, key=lambda r: r[spec['x']])
                ax.plot([r[spec['x']] for r in ordered], [np.nan if r[spec['y']] is None else r[spec['y']] for r in ordered], marker='o', label=group)
            else:
                order = spec['x_order']; width = .8/len(groups)
                if len(x) != len(set(x)) or any(a not in order for a in x):
                    plt.close(fig); raise ValueError('Duplicate or out-of-domain bar category')
                ax.bar([order.index(a)-.4+width*(gi+.5) for a in x], y, width, label=group)
                ax.set_xticks(range(len(order)), order)
        if len(groups) > 1: ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.2)
    else:
        plt.close(fig); raise ValueError('Unsupported figure template')
    ax.set(xlabel=spec.get('x_label', spec['x']), ylabel=spec.get('y_label', spec['y']), title=spec['title'])
    if synthetic:
        fig.text(.5, .015, 'SYNTHETIC FIXTURE — NOT SCIENTIFIC RESULTS', ha='center', color='#a32121', weight='bold', fontsize=8)
    elif omitted:
        fig.text(.5, .015, f'Unavailable observations/cells: {omitted}; NA is not zero', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .075, 1, 1])
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(output.with_suffix('.'+ext), dpi=180)
    plt.close(fig)
    return {'synthetic': synthetic, 'unavailable': omitted, 'files': [str(output.with_suffix('.'+x)) for x in ('png', 'pdf')]}


def synthetic_gallery(output):
    """Small, labelled regression fixtures; never written into real result tables."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    e, p = ['E'+str(i) for i in range(6)], ['P'+str(i) for i in range(4)]
    cells = [dict(E=x, P=y, value=None if (i+j)%5 == 0 else (i+j+1)/10) for i,x in enumerate(e) for j,y in enumerate(p)]
    reports = []
    for name, title, difference in (
        ('performance', 'Target-space extraction performance', False),
        ('setting_difference', 'Matched SFT minus zero-shot difference', True),
        ('common_space', 'Performance in a fixed coarse target space', False)):
        rows = [{**r, 'value': None if r['value'] is None else r['value']-.4} for r in cells] if difference else cells
        reports.append(plot(rows, dict(kind='heatmap', x='P', y='E', value='value', x_order=p, y_order=e,
                                       title=title, difference=difference), output/name, synthetic=True))
    configurations = [
        ('reference_prediction', 'Reference versus predicted semantic measurements', 'scatter',
         'Reference score', 'Prediction score', ('support', 'completeness')),
        ('certainty_recall', 'Certainty-dependent extraction recall', 'lines',
         'Source sentence certainty', 'Relation existence recall', ('zero-shot', 'SFT')),
        ('f1_completeness', 'Classification and information retention', 'scatter',
         'Common-space strict typed F1', 'Overall retained-information coverage', ('BioRED', 'BC8')),
        ('corpus_comparison', 'Matched corpus comparison', 'scatter',
         'BioRED common-space strict typed F1', 'BC8 common-space strict typed F1', ('zero-shot', 'SFT')),
    ]
    for name, title, kind, xlabel, ylabel, groups in configurations:
        fixtures = [dict(x=float(i+1) if name == 'certainty_recall' else (i+1)/6,
                         y=(i+1)/7+g*.05, group=group)
                    for g, group in enumerate(groups) for i in range(5)]
        reports.append(plot(fixtures, dict(kind=kind, x='x', y='y', group='group',
                                          x_label=xlabel, y_label=ylabel, title=title),
                            output/name, synthetic=True))
    dump(output/'SYNTHETIC_ONLY.json', {'purpose': 'rendering_regression_not_empirical_evidence', 'figures': reports})
    return reports


def representation_digest(package):
    """Concise factual presentation of reused final tables; write only on BP1."""
    package = Path(package)
    def read(name):
        with (package/name).open() as handle:
            return list(csv.DictReader(handle))
    counts = read('current_category_counts_and_cuts.csv')
    information = [r for r in read('current/tables/information_metrics.csv') if r['native'] == 'ALL']
    lines = ['# Completed representation analyses', '',
             'These results describe the frozen representation and candidate population. Formal extraction and semantic evaluations have not been executed.', '',
             '## Final category vocabulary and cuts', '',
             '| Family | Level | Permitted categories | Local cut |', '|---|---|---:|---|']
    lines += [f"| {r['kind']} | {r['level']} | {r['categories']} | {r['local_cut']} |" for r in counts]
    lines += ['', 'The predicate vocabulary counts positive categories; the empty relation set is the negative outcome, not an additional positive category.', '',
              '## Label information and effective category counts', '',
              'The following cells are copied from the accepted final table. Entropy describes the label distribution, not the semantic completeness of source statements.', '',
              '| Level | Weighting | Entropy (bits) | Effective categories | Increment (bits) | Observed categories |',
              '|---|---|---:|---:|---:|---:|']
    lines += [f"| {r['level']} | {r['weighting']} | {r['H_bits']} | {r['effective_K']} | {r['delta_bits']} | {r['K_observed']} |" for r in information]
    native = read('current/tables/native_support.csv')
    lines += ['', '## Native exposure', '', '| Native type | Concepts | Candidate arguments | Positive candidate arguments |', '|---|---:|---:|---:|']
    lines += [f"| {r['native']} | {r['concepts']} | {r['candidate_arguments']} | {r['positive_candidate_arguments']} |" for r in native]
    lines += ['', 'The constructed schema contains six native types; the principal training candidate population exposes four. Refinement depth is unequal across types. Operational residual categories record mapping limitations, rather than biological information expressed in the source.', '',
              '## Retention and residual coverage', '',
              'The tables below are copied from the accepted integrated report. They retain their original population definitions. Annotation retention and retained positive/negative candidate counts must not be conflated.', '']
    report = (package/'integrated/REPORT.zh.md').read_text()
    for table in markdown_tables(report):
        if table['section'].startswith(('## 2.', '## 3.')):
            lines += [table['section'].replace('##', '###', 1), '', table['markdown'], '']
    lines += ['BC8 has higher residual coverage than BioRED at refined entity levels. BioRED test has especially reduced Gene–Gene positive relation coverage. These are representation and selection limitations, not demonstrated model performance differences. Held-out descriptive statistics do not alter the frozen design.', '',
              '## Table and figure index', '',
              '- `current/tables/horizontal_calibration.csv`: per-type horizontal refinement and information increments.',
              '- `current/tables/actual_refinement.csv` and `candidate_transitions.csv`: affected concepts, arguments, mentions and candidates.',
              '- `current/tables/category_support.csv`: support and sparsity; `type_pair_support.csv`: pair support.',
              '- `current/tables/evaluation_mapping_coverage.csv`: current resource mapping and external-vocabulary coverage; distinguish statuses and denominators.',
              '- `historical_stage3b/resource_status_summary.csv`: resource provenance from the redesign stage; its construction population is historical.',
              '- `current/figures/`: eight accepted figure pairs, reused byte for byte.',
              '- `integrated/residual_all_annotations.PRIVATE.json`: annotation-population residual counts, distinct from candidate-argument residual rates.',
              '- `frozen_training/`: accepted training selection and workload, describing planned execution rather than model results.', '',
              'Complete source identities and checksums are recorded in `SOURCE_REUSE.PRIVATE.json`. Historical given-type extraction results are excluded from the new formal matrix.']
    (package/'representation_results.en.md').write_text('\n'.join(lines)+'\n')
    return {'status': 'completed_representation_only', 'new_prediction_results': False}
