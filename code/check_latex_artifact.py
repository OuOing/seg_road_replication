"""Check all six compiled tables against the canonical frozen article source."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import unicodedata
from pypdf import PdfReader


def main():
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--editorial-update',action='store_true');parser.add_argument('--compact-references',action='store_true');parser.add_argument('--cross-pipeline-update',action='store_true');args=parser.parse_args()
    suffix=('_editorial' if args.editorial_update else '')+('_compact' if args.compact_references else '')+('_cross_pipeline' if args.cross_pipeline_update else '')
    root=Path(__file__).resolve().parents[1];pdf=root/('runs/tex_font_route/compiled_ams'+suffix+'/event_semantics_draft.pdf')
    article=json.loads((root/'manuscripts/event_semantics_article_source.json').read_text())
    reader=PdfReader(pdf);text='\n'.join(page.extract_text() or '' for page in reader.pages)
    compact=lambda s:re.sub(r'\s+','',unicodedata.normalize('NFKD',s))
    flat=compact(text);tables=[v for kind,v in article['blocks'] if kind=='table'];assert len(tables)==6
    cells=0
    for i,table in enumerate(tables,1):
        start=flat.index(f'Table{i}:');window=flat[start:start+2200]
        for row in table['rows'][1:]:
            expected=compact(''.join(map(str,row)))
            if expected not in window:raise ValueError(f'Compiled table {i} row differs: {row}')
            cells+=len(row)-1
    assert cells==89 and all(f'Figure{i}:' in flat for i in (1,2))
    for token in ('99,301','15,221','9,955','5,266','0.4358','0.3666','1,057','6,355','3,546'):
        assert token in text
    if args.cross_pipeline_update:
        for token in ('2,807','26,943','0.963643','0.961065','0.583227','0.561921','20,236','10.4%'):
            assert token in text
    assert '[?]' not in text and '\ufffd' not in text
    log=(pdf.parent/'event_semantics_draft.log').read_text(encoding='utf-8',errors='replace')
    assert 'undefined references' not in log.lower() and 'overfull \\hbox' not in log.lower()
    report={'all_passed':True,'pages':len(reader.pages),'table_count':6,'numeric_cells_checked':cells,'figures':2,
        'reference_count':len(article['references']),'key_denominators_present':True,'missing_citation_markers':False,
        'overfull_hbox':False,'underfull_hbox_retained':'Underfull \\hbox' in log,
        'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'scope':'Compiled PDF table transcription, key-token and log checks; not a scientific re-evaluation or visual inspection'}
    out=root/('experiments/results/2026-12-12/latex_offline_fonts_ams'+suffix+'/pdf_content_check.json')
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
