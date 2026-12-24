"""Собрать входной ZIP основного расчета из файлов текущей версии проекта."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path('artifacts/research_18_24/local/24_evaluation')
RELOCATED = {
    'main_constraints.txt': 'config/main_constraints.txt',
    **{f'{name}_point26.py': f'scripts/colab/{name}_point26.py'
       for name in ('run', 'check')},
    **{f'reference/{name}': REFERENCE / name
       for name in ('metrics.csv', 'evaluation_receipt.json')},
}


def package(destination, workbooks=None):
    manifest = json.loads(Path(__file__).with_name('point26_inputs.json').read_text())
    inputs = {}
    for name, expected_hash in manifest.items():
        path = ROOT / RELOCATED.get(name, name)
        if workbooks is not None and Path(name).parent == Path('data/raw'):
            path = workbooks / Path(name).name
        if not path.is_file():
            raise FileNotFoundError(f'Отсутствует вход основного расчета: {path}')
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected_hash:
            raise ValueError(f'Файл {name} отличается от проверенного входа основного расчета')
        inputs[name] = data

    with ZipFile(destination, 'x', compression=ZIP_DEFLATED) as archive:
        for name, data in inputs.items():
            archive.writestr(name, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', nargs='?', type=Path,
                        default=Path('vkr_point26_input.zip'))
    parser.add_argument('--workbooks', type=Path,
                        help='Каталог с разрешенными исходными X_bp.xlsx и X_nup.xlsx')
    args = parser.parse_args()
    package(args.destination, args.workbooks)
