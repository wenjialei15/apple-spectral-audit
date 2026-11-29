"""Extract the original measured spectra from the publisher's XLSX supplement."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np


URL = 'https://mdpi-res.com/d_attachment/plants/plants-10-00310/article_deploy/plants-10-00310-s001.zip'
DOI = 'https://doi.org/10.3390/plants10020310'
SHA256 = 'e76c09d07dcb9333c26b370360a9d8b95dcead000ec635d7db8b2c41cdf3b846'
Q = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL_ID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
SHEETS = {'brown_hyper': (50, 36), 'brown_point': (44, 34), 'red_hyper': (50, None),
          'red_point': (44, None), 'green_hyper': (43, None), 'green_point': (45, None)}
GRID = np.arange(440, 781, dtype=int)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(path):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=50) as response:
            data = response.read(15_000_000)
        if sha(data) != SHA256:
            raise ValueError('Unexpected publisher archive digest')
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    contents = path.read_bytes()
    if sha(contents) != SHA256:
        raise ValueError('Archive does not match the pinned publisher supplement')
    return contents


def parse_rows(workbook, location, shared):
    root = ET.fromstring(workbook.read(location))
    for row in root.find(Q + 'sheetData'):
        cells = {}
        for cell in row:
            value = cell.findtext(Q + 'v')
            if value is not None:
                cells[re.sub(r'\d+', '', cell.attrib['r'])] = shared[int(value)] if cell.get('t') == 's' else value
        yield cells


def numeric_rows(rows, header, columns):
    parsed = []
    for row in rows[header + 1:]:
        try:
            wavelength = float(row.get('A', ''))
        except ValueError:
            continue
        if 390 <= wavelength <= 1020 and all(column in row for column in columns):
            values = [float('nan') if row[column] == 'missing values' else float(row[column]) for column in columns]
            parsed.append((wavelength, *values))
    matrix = np.asarray(sorted(parsed), dtype=np.float64)
    if not len(matrix) or np.any(np.diff(matrix[:, 0]) <= 0) or np.isinf(matrix).any():
        raise ValueError('Bad spectral axis or invalid reflectance values')
    return matrix


def extract(archive):
    with ZipFile(io.BytesIO(archive)) as supplement:
        spreadsheet = supplement.read('supplementary_data.xlsx')
    records = []
    with ZipFile(io.BytesIO(spreadsheet)) as workbook:
        shared = [''.join(item.itertext()) for item in ET.fromstring(workbook.read('xl/sharedStrings.xml'))]
        relationships = {r.attrib['Id']: f"xl/{r.attrib['Target']}"
                         for r in ET.fromstring(workbook.read('xl/_rels/workbook.xml.rels'))}
        sheets = ET.fromstring(workbook.read('xl/workbook.xml')).find(Q + 'sheets')
        for sheet in sheets:
            name = sheet.attrib['name']
            if name not in SHEETS:
                continue
            count, sunscald_max = SHEETS[name]
            tissue, device = name.split('_')
            raw = list(parse_rows(workbook, relationships[sheet.attrib[REL_ID]], shared))
            header = next(i for i, row in enumerate(raw) if row.get('A', '').lower().startswith('wavelength'))
            # A header may contain a numeric calculation column without a spectrum.
            columns = [(column, int(cell)) for column, cell in raw[header].items()
                       if column != 'A' and cell.isdigit() and 1 <= int(cell) <= count
                       and any(column in row for row in raw[header + 1:])]
            if len(columns) != count or {n for _, n in columns} != set(range(1, count + 1)):
                raise ValueError(f'Unexpected numbered reflectance columns in {name}: {columns}')
            matrix = numeric_rows(raw, header, [column for column, _ in columns])
            if len(matrix) != (204 if device == 'hyper' else 201) or matrix[0, 0] > GRID[0] or matrix[-1, 0] < GRID[-1]:
                raise ValueError(f'Unexpected wavelength range or missing data in {name}')
            for index, (_, serial) in enumerate(columns):
                values = matrix[:, index + 1]
                kind = tissue if tissue != 'brown' else 'sunscald' if serial <= sunscald_max else 'scab'
                observed = np.isfinite(values)
                wavelengths = matrix[observed, 0]
                if wavelengths[0] > GRID[0] or wavelengths[-1] < GRID[-1] or not observed[
                    (matrix[:, 0] >= GRID[0]) & (matrix[:, 0] <= GRID[-1])
                ].all():
                    raise ValueError(f'Missing observations within the common wavelength interval in {name}-{serial}')
                resampled = np.interp(GRID, wavelengths, values[observed])
                records.append({'id': f'{name}-{serial:02d}', 'sheet': name, 'number': serial, 'instrument': device,
                                'category': kind, 'damaged': tissue == 'brown',
                                'fingerprint': sha(values.astype('<f8').tobytes()),
                                'reflectance': resampled.round(7).tolist()})
    if Counter(record['instrument'] for record in records) != {'hyper': 143, 'point': 133}:
        raise ValueError('Unexpected total of spectra')
    return {'source': DOI, 'archive_url': URL, 'archive_sha256': SHA256, 'workbook_sha256': sha(spreadsheet),
            'grid_nm': GRID.tolist(), 'records': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('.cache/mdpi.zip'))
    parser.add_argument('--output', type=Path, default=Path('data/spectra.json'))
    opts = parser.parse_args()
    dataset = extract(fetch(opts.archive))
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    opts.output.write_bytes((json.dumps(dataset, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
    print(Counter((record['instrument'], record['category']) for record in dataset['records']))


if __name__ == '__main__':
    main()
