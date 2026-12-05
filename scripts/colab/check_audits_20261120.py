"""Проверки входов PH и выходов исследовательских аудитов."""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook


TOLERANCE = 1e-10


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_ph_inputs(ph_input, raw_inputs, external_manifest):
    checked = {}
    for stem in ('bp', 'nup'):
        book_path = raw_inputs / f'X_{stem}.xlsx'
        csv_path = ph_input / f'{stem}_original.csv'
        workbook = load_workbook(book_path, read_only=True, data_only=True)
        try:
            sheet_rows = iter(workbook.active.values)
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                csv_rows = csv.reader(stream)
                header = next(sheet_rows)
                if header[0] is not None or next(csv_rows) != ['source_index', *header[1:]]:
                    raise ValueError(f'{csv_path.name}: заголовки отличаются от XLSX')
                rows = 0
                for rows, (source, derived) in enumerate(
                    zip(sheet_rows, csv_rows, strict=True), start=1
                ):
                    if len(source) != len(header) or len(derived) != len(header) or any(
                        float(a) != float(b) for a, b in zip(source, derived, strict=True)
                    ):
                        raise ValueError(f'{csv_path.name}: строка {rows + 1} отличается от XLSX')
        finally:
            workbook.close()
        checked[csv_path.name] = {
            'rows': rows,
            'columns': len(header),
            'sha256': digest(csv_path),
            'xlsx_sha256': digest(book_path),
        }

    for name, expected in json.loads(external_manifest.read_text()).items():
        actual = digest(ph_input / name)
        if actual != expected:
            raise ValueError(f'Изменен внешний научный источник PH: {name}')
        checked[name] = {'sha256': actual, 'source': 'external'}
    return checked


def equal_value(left, right):
    if left == right:
        return True
    try:
        a, b = float(left), float(right)
    except ValueError:
        return False
    return (math.isnan(a) and math.isnan(b)) or math.isclose(
        a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE
    )


def equal_csv(reference, result):
    tables = [list(csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
              for raw in (reference, result)]
    left, right = tables
    if not left or not right or len(left) != len(right) or left[0] != right[0]:
        return False
    return all(len(a) == len(b) and all(equal_value(x, y) for x, y in zip(a, b))
               for a, b in zip(left[1:], right[1:]))


def compare_outputs(destination, archive_path, manifest_path, snapshot_sha256, inputs):
    with manifest_path.open(encoding='utf-8', newline='') as stream:
        entries = list(csv.DictReader(stream))
    if (Counter(row['comparison'] for row in entries) != {'bytes': 45, 'numeric': 8}
            or len({row['reference'] for row in entries}) != 53
            or len({row['output'] for row in entries}) != 53):
        raise ValueError('В манифесте должны быть 53 уникальные пары контрольных файлов')

    results = []
    with ZipFile(archive_path) as archive:
        for entry in entries:
            reference_name = entry['reference']
            actual_path = destination / entry['output']
            expected_hash = entry['sha256']
            actual_hash = None
            if reference_name not in archive.namelist():
                status = 'missing_reference'
            else:
                reference = archive.read(reference_name)
                if sha256(reference).hexdigest() != expected_hash:
                    status = 'invalid_reference_sha256'
                elif not actual_path.is_file():
                    status = 'missing_output'
                else:
                    actual = actual_path.read_bytes()
                    actual_hash = sha256(actual).hexdigest()
                    status = 'different'
                    if reference == actual:
                        status = 'bytes'
                    elif entry['comparison'] == 'numeric' and equal_csv(reference, actual):
                        status = 'numeric'
            results.append({**entry, 'actual_sha256': actual_hash, 'status': status})

    summary = dict(Counter(r['status'] for r in results))
    report = destination / 'comparison_manifest.json'
    report.write_text(json.dumps({
        'candidate_manifest_sha256': snapshot_sha256,
        'reference_archive_sha256': digest(archive_path),
        'input_sha256': inputs,
        'atol': TOLERANCE,
        'rtol': TOLERANCE,
        'summary': summary,
        'files': results,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Сверка 53 файлов: {summary}. Протокол: {report}', flush=True)
    failures = [f"{r['output']} ({r['status']})" for r in results
                if r['status'] not in ('bytes', 'numeric')]
    if failures:
        raise ValueError('Сверка выходов не пройдена:\n' + '\n'.join(failures))
