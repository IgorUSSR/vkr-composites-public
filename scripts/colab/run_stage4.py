"""Воспроизведение расчетов из проверенного снимка файлов."""
from pathlib import Path, PurePosixPath
from hashlib import sha256
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
PH = Path('audits/colab_20261120/ph/input')
EXPECTED = json.loads((ROOT / 'config/replay_inputs.json').read_text(encoding='utf-8'))
BASE_ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0', MPLBACKEND='Agg',
                PYTHONDONTWRITEBYTECODE='1')
BASE_ENV.pop('PYTHONPATH', None)
NOTEBOOKS = {
    '22_1': 'ВКР_Пункт_22.1_Нулевая_строка_X_nup_ред1.0.ipynb',
    '22_2': 'ВКР_Пункт_22.2_Пропущенный_режим_X_nup_ред1.0.ipynb',
    'pairs': 'ВКР_Эксперимент_1000_пар_ред1.0.ipynb',
}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def checked_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or '..' in path.parts or '\\' in name:
        raise ValueError(f'Некорректный путь: {name}')
    if any(part in ('.git', '__pycache__') for part in path.parts):
        raise ValueError(f'Служебный путь: {name}')
    return path


def verify_snapshot(root, *, staged=False):
    manifest = root / 'SHA256SUMS.txt'
    entries = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        if name in entries:
            raise ValueError(f'Дублирующий путь: {name}')
        entries[name] = digest
    if staged:
        extensions = {
            str(PH / Path(name).name): digest
            for name, digest in EXPECTED['members'].items() if name.startswith('ph/')
        }
        if entries.keys() & extensions.keys():
            raise ValueError('Внешний вход перезаписывает файл снимка')
        entries.update(extensions)
        for name, digest in EXPECTED['workbooks'].items():
            entries.setdefault(f'data/raw/{name}', digest)
    actual = set()
    for path in root.rglob('*'):
        if path.relative_to(root).parts[0] == '.git':
            continue
        if path.is_symlink():
            raise ValueError(f'Ожидался обычный файл: {path}')
        if path.is_file() and path != manifest:
            actual.add(path.relative_to(root).as_posix())
    if actual != set(entries):
        raise ValueError(f'Состав снимка отличается: {sorted(actual ^ set(entries))}')
    for name, digest in entries.items():
        if sha(root / checked_name(name)) != digest:
            raise ValueError(f'SHA-256 отличается: {name}')
    return sha(manifest)


def materialize_inputs(package, inputs, source):
    if sha(package) != EXPECTED['zip_sha256']:
        raise ValueError('SHA-256 пакета входов отличается')
    with ZipFile(package) as archive:
        members = EXPECTED['members']
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError('Состав пакета входов отличается')
        for name, digest in members.items():
            content = archive.read(name)
            if sha256(content).hexdigest() != digest:
                raise ValueError(f'Изменен входной файл: {name}')
            path = inputs / checked_name(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            if name.startswith('ph/'):
                target = source / PH / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    raw = source / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    with ZipFile(inputs / 'original.zip') as archive:
        for name, digest in EXPECTED['workbooks'].items():
            content = archive.read(name)
            if sha256(content).hexdigest() != digest:
                raise ValueError(f'XLSX контрольного архива отличается: {name}')
            target = raw / name
            if target.exists():
                if sha(target) != digest:
                    raise ValueError(f'XLSX кандидата отличается: {name}')
            else:
                target.write_bytes(content)


class Audit:
    def __init__(self, root, package):
        self.root = root
        self.source = root / 'source'
        self.inputs = root / 'inputs'
        self.package = package
        self.out = root / 'outputs'
        self.out.mkdir(parents=True, exist_ok=True)
        self.runtime = 'Google Colab CPU' if os.environ.get('VKR4_COLAB') == '1' else 'Локальный CPU'

    def command(self, args, cwd, name, env=BASE_ENV):
        log_path = self.out / (name + '.log')
        with log_path.open('w', encoding='utf-8') as log:
            with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8') as child:
                for line in child.stdout:
                    log.write(line)
                    if line.startswith(('НАЧАЛО', 'ГОТОВО', 'Сверка', 'Ячейка')):
                        print(line.rstrip(), flush=True)
                code = child.wait()
        if code:
            raise RuntimeError(f'{name}: код {code}\n{log_path.read_text()[-4500:]}')

    def initialize(self):
        manifest_hash = verify_snapshot(ROOT)
        from verify_stage4_followups import notebook_source
        for key in ('22_1', 'pairs'):
            notebook_source(ROOT / 'notebooks' / NOTEBOOKS[key], key)
        if sha(self.package) != EXPECTED['zip_sha256']:
            raise ValueError('SHA-256 пакета входов отличается')
        if not self.source.exists():
            if self.inputs.exists():
                raise ValueError('Для запуска нужен новый рабочий каталог')
            shutil.copytree(ROOT, self.source, ignore=shutil.ignore_patterns(".git"))
            materialize_inputs(self.package, self.inputs, self.source)
        if verify_snapshot(self.source, staged=True) != manifest_hash:
            raise ValueError('Манифест подготовленного снимка отличается')
        for name, digest in EXPECTED['members'].items():
            if sha(self.inputs / name) != digest:
                raise ValueError(f'Изменен подготовленный вход: {name}')
        dump(self.out / 'identity.json', dict(candidate_manifest_sha256=manifest_hash,
                                             input_zip_sha256=sha(self.package),
                                             historical_code_commit=EXPECTED['historical_code_commit'],
                                             environment=self.runtime, python=sys.version,
                                             platform=platform.platform()))

    def dependencies(self, name, arguments):
        target = self.root / f'packages_{name}'
        if not (target / '.installed').exists():
            self.command([sys.executable, '-m', 'pip', 'install', '--target', target, *arguments],
                         self.root, name + '_packages')
            (target / '.installed').touch()
        versions = {d.metadata['Name']: d.version for d in importlib.metadata.distributions(path=[str(target)])}
        dump(self.out / f'{name}_environment.json', dict(python=sys.version, environment=self.runtime, packages=versions))
        return dict(BASE_ENV, PYTHONPATH=str(target))

    def build_main_package(self):
        package = self.root / 'vkr_point26_input.zip'
        if not package.exists():
            self.command([sys.executable, self.source / 'scripts/colab/package_point26.py', package],
                         self.source, 'main_package')
        expected = json.loads((self.source / 'scripts/colab/point26_inputs.json').read_text())
        with ZipFile(package) as zipped:
            if sorted(zipped.namelist()) != sorted(expected) or any(
                sha256(zipped.read(name)).hexdigest() != digest for name, digest in expected.items()
            ):
                raise ValueError('Пакет основной цепочки отличается от манифеста')
        return package

    def main(self):
        work = self.root / 'main'
        work.mkdir()
        package = self.build_main_package()
        with ZipFile(package) as zipped:
            zipped.extractall(work)
        self.command([sys.executable, '-u', 'run_point26.py'], work, 'main',
                     dict(BASE_ENV, PIP_CONSTRAINT=str(self.source / 'config/main_constraints.txt'),
                          VKR_RUNTIME=self.runtime))
        output = self.out / 'main'
        shutil.move(work / 'export', output)
        steps = json.loads((output / 'logs/status.json').read_text())
        assert len(steps) == 18 and all(s['returncode'] == 0 for s in steps)
        refs = json.loads((self.inputs / 'main_preparation_reference.json').read_text())
        observed = {name: sha(output / name) for name in refs}
        assert refs == observed
        counts = {key: len(read_csv(output / 'artifacts/splits/colab' / f'{key}_indices.csv')) for key in ('train', 'test')}
        assert counts == {'train': 655, 'test': 281}
        dump(self.out / 'main_preparation.json', dict(package=sha(package), counts=counts, files=observed))

    def research(self):
        env = self.research_dependencies()
        self.command([sys.executable, '-u', 'scripts/colab/run_audits_20261120.py', self.out / 'research',
                      '--reference-zip', self.inputs / 'research_reference.zip',
                      '--dictionary-source', self.inputs / 'dictionary_source.txt'],
                     self.source, 'research', env)

    def research_dependencies(self):
        return self.dependencies('research', ['-r', self.source / 'audits/colab_20261120/requirements.txt'])

    def notebook(self, key):
        if key == 'pairs':
            env = self.dependencies(key, ['numpy==2.3.5', 'pandas==2.2.3', 'scipy==1.17.0',
                                          'scikit-learn==1.8.0', 'catboost==1.2.8', 'openpyxl==3.1.5'])
        else:
            env = self.research_dependencies()
        work = self.out / key
        work.mkdir()
        for name in EXPECTED['workbooks']:
            shutil.copyfile(self.source / 'data/raw' / name, work / name)
        if key == '22_1':
            shutil.copyfile(self.source / 'reference/22_1_baseline.csv', work / '22_1_baseline.csv')
        name = NOTEBOOKS[key]
        self.command([sys.executable, '-u', CODE / 'run_notebook.py', self.source / 'notebooks' / name,
                      work / name], work, key, env)
        if key == '22_2':
            self.replace_comparison(work)
        else:
            self.verify_followup_notebook(key, work, name, env)
        for xlsx in work.glob('*.xlsx'):
            xlsx.unlink()
        if key == '22_1':
            (work / '22_1_baseline.csv').unlink()

    def verify_followup_notebook(self, key, work, name, env):
        code = """
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from verify_stage4_followups import notebook_source, verify_pairs, verify_zero

label = sys.argv[1]
notebook, work, expected, receipt = map(Path, sys.argv[2:])
_, code_sha = notebook_source(notebook, label)
with ZipFile(expected) as reference:
    check = verify_zero if label == '22_1' else verify_pairs
    result = check(work, reference)
receipt.write_text(json.dumps(dict(code_sha256=code_sha, **result), ensure_ascii=False, indent=2))
"""
        self.command([sys.executable, '-c', code, key, self.source / 'notebooks' / name, work,
                      self.inputs / 'stage4_colab_reference.zip', self.out / f'{key}_verification.json'],
                     CODE, f'{key}_compare', env)

    def replace_comparison(self, work):
        actual = read_csv(work / 'Пункт_22.2_баллы_20_вариантов.csv')
        reference = read_csv(self.inputs / '22_2_reference.csv')
        assert len(actual) == len(reference) == 20
        for a, b in zip(actual, reference):
            assert all(a[k] == b[k] for k in ('шаг', 'плотность', 'место_1', 'место_2'))
            assert all(f'{float(a[k]):.6f}' == f'{float(b[k]):.6f}' for k in ('балл_1', 'балл_2'))
        row = next(a for a in actual if (a['шаг'], a['плотность']) == ('4', '47'))
        assert (row['место_1'], row['место_2']) == ('9', '4')
        dump(self.out / '22_2_comparison.json', dict(rows=20, scores_matched=40, ranks_matched=40, actual=row))

    def followup(self):
        experiment = self.source / 'experiments/point26_followup'
        env = self.dependencies('followup', ['-r', experiment / 'requirements.txt'])
        self.command([sys.executable, '-u', '-m', 'src.point26_followup', self.inputs / 'original.zip', self.out / 'followup'],
                     experiment, 'followup', env)
        code = """
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import pandas as pd

output = Path(sys.argv[1])
receipt = {}
with ZipFile(sys.argv[2]) as reference:
    names = sorted(n for n in reference.namelist() if n.endswith('.csv'))
    assert len(names) == 11
    for name in names:
        old = reference.read(name)
        new = (output / 'followup' / name).read_bytes()
        if old != new:
            pd.testing.assert_frame_equal(pd.read_csv(BytesIO(old), float_precision='round_trip'),
                                          pd.read_csv(BytesIO(new), float_precision='round_trip'),
                                          check_exact=False, atol=1e-8, rtol=1e-8)
        receipt[name] = 'bytes' if old == new else 'numeric'
(output / 'followup_comparison.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
"""
        self.command([sys.executable, '-c', code, self.out, self.inputs / 'followup_reference.zip'],
                     self.root, 'followup_compare', env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work_dir', type=Path)
    accepted = ['verify', 'package', 'main', 'research', '22_1', '22_2', 'pairs', 'followup']
    parser.add_argument('stage', choices=accepted)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'data/inputs.zip')
    args = parser.parse_args()
    if args.work_dir.resolve().is_relative_to(ROOT):
        parser.error('Рабочий каталог должен находиться вне снимка')
    audit = Audit(args.work_dir.resolve(), args.inputs.resolve())
    audit.initialize()
    if args.stage == 'verify':
        print('Проверены снимок, исходные XLSX и эталоны', flush=True)
        return
    if args.stage == 'package':
        package = audit.build_main_package()
        print(package, sha(package), flush=True)
        return
    receipt = audit.out / f'{args.stage}_status.json'
    start = time.monotonic()
    try:
        if args.stage in NOTEBOOKS:
            audit.notebook(args.stage)
        else:
            getattr(audit, args.stage)()
    except Exception as error:
        dump(receipt, dict(status='failed', error=str(error), elapsed=time.monotonic() - start))
        raise
    dump(receipt, dict(status='passed', elapsed=time.monotonic() - start))
    print(f'ГОТОВО {args.stage}', flush=True)


if __name__ == '__main__':
    main()
