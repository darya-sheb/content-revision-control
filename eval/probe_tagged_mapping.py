"""Offline experiment: source labels in a diagnostic PDF, not edit permissions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

import pymupdf
from eval.run_full_eval import REAL, SYNTH, fixture, jl, load_document, match_targets
from patch_preview import build_pdf
from pdf_mapping import anchors


def instrument(source, entries):
    ordered = sorted(entries, key=lambda x: x['start_offset'])
    labels = {f'CRC{i:04d}': e['fragment_id'] for i, e in enumerate(ordered)}
    preamble = [r'\def\CRCProperties{}', r'\def\CRCOCGs{}']
    for label in labels:
        preamble.extend([
            rf'\immediate\pdfobj{{<< /Type /OCG /Name ({label}) >>}}',
            rf'\xdef\CRCProperties{{\CRCProperties /{label} \the\pdflastobj\space 0 R }}',
            r'\xdef\CRCOCGs{\CRCOCGs \the\pdflastobj\space 0 R }',
        ])
    preamble.extend([
        r'\edef\CRCInstall{\noexpand\pdfpageresources{/Properties << \CRCProperties >>}'
        r'\noexpand\pdfcatalog{/OCProperties << /OCGs [\CRCOCGs] /D << /ON [\CRCOCGs] >> >>}}',
        r'\CRCInstall',
    ])
    pos = source.index(r'\begin{document}')
    parts = [source[:pos], '\n'.join(preamble), '\n']
    for label, e in zip(labels, ordered):
        a, b = e['start_offset'], e['end_offset']
        if not pos <= a < b <= len(source) or source[a:b] != e['latex']:
            raise ValueError(f'Invalid source range: {e["fragment_id"]}')
        parts.append(source[pos:a])
        parts.append(rf'\pdfliteral direct{{/OC /{label} BDC}}')
        parts.append(source[a:b])
        # A trailing comment without newline would hide the closing marker.
        last = source[a:b].split('\n')[-1]
        if '%' in last:
            parts.append('\n')
        parts.append(r'\pdfliteral direct{EMC}')
        pos = b
    parts.append(source[pos:])
    return ''.join(parts), labels


def signature(page):
    def point(values):
        return tuple(round(v, 3) for v in values)
    return Counter((c[0], s['font'], point(c[2]), point(c[3]))
                   for s in page.get_texttrace() for c in s['chars'])


def probe(folder, dataset, out):
    cat, scope, source, before_map = load_document(folder)
    tagged, labels = instrument(source, cat)
    candidate, seconds = build_pdf(tagged, out / dataset, 120)
    bad_pages = []
    by_id = defaultdict(list)
    with pymupdf.open(folder / 'document.pdf') as old, pymupdf.open(candidate) as new:
        if len(old) != len(new):
            raise ValueError(f'Page count changed: {len(old)} -> {len(new)}')
        names = {g['name'] for g in new.get_ocgs().values()}
        if not set(labels) <= names:
            raise ValueError('Missing diagnostic PDF layers')
        for page_nr, (a, b) in enumerate(zip(old, new), 1):
            # A diagnostic build must not change any displayed content.
            if (a.rect != b.rect or signature(a) != signature(b)
                    or a.get_pixmap(alpha=False).samples != b.get_pixmap(alpha=False).samples):
                bad_pages.append(page_nr)
            for span in b.get_texttrace():
                fid = labels.get(span.get('layer'))
                if fid is None:
                    continue
                for c in span['chars']:
                    if not chr(c[0]).isspace():
                        by_id[fid].append((page_nr, c[0], c[2], c[3]))
    print('Build:', seconds, 's; pages changed:', bad_pages, flush=True)
    if bad_pages:
        print('REJECTED: diagnostic build changes PDF; no mapping promoted', flush=True)
    statuses = {}
    for e in cat:
        fid = e['fragment_id']
        glyphs = by_id[fid]
        pages = {x[0] for x in glyphs}
        positions = anchors(e['latex'])
        n_anchors = sum(any(abs(g[2][0]-x) <= .8 and abs(g[2][1]-y) <= .8
                            for g in glyphs) for x, y in positions)
        # Marking is a diagnostic candidate, not verified ownership.
        status = 'candidate' if glyphs and pages == {e['pdf_page']} and not bad_pages else 'unresolved'
        statuses[fid] = dict(status=status, old_status=before_map[fid]['status'], glyphs=len(glyphs),
                             pages=sorted(pages), anchors=len(positions), exact_anchor_hits=n_anchors)
    print('Fragments:', Counter(x['status'] for x in statuses.values()), flush=True)
    print('Previously unverified:', Counter(x['status'] for x in statuses.values()
                                            if x['old_status'] == 'unverified'), flush=True)
    originals = {x['fragment_id']: x for x in jl(f'eval/fragments/{dataset}_fragments.jsonl')}
    for case in jl(f'eval/inputs/{dataset}_inputs.jsonl'):
        target = originals.get(case['input']['target_fragment_id'])
        if target is None:
            continue
        ids = match_targets(target, cat, dataset == 'synthetic')
        if any(before_map[fid]['status'] != 'verified' for fid in ids):
            print(case['id'], [(fid, statuses[fid]) for fid in ids], flush=True)
    (out / f'{dataset}.json').write_text(json.dumps(statuses, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['student', 'synthetic', 'all'], default='all')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for dataset, folder in [('student', REAL), ('synthetic', SYNTH)]:
        if args.dataset not in (dataset, 'all'):
            continue
        if dataset == 'synthetic':
            fixture()
        probe(folder, dataset, args.out)


if __name__ == '__main__':
    main()
