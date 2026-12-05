import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

def run_audits(incoming, root, install=False):
    root.mkdir(parents=True, exist_ok=False)
    outputs = root / 'outputs'
    outputs.mkdir()
    labels = {'ds': 'ds.zip', 'ph': 'ph.zip', 'bp': 'bp.zip', 'original': 'original.zip'}
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    summary = {'platform': platform.platform(), 'python': sys.version, 'input_sha256': {}, 'checks': {}}
    for label, name in labels.items():
        archive = incoming / name
        summary['input_sha256'][name] = hashlib.sha256(archive.read_bytes()).hexdigest()
        with ZipFile(archive) as z:
            if z.testzip() or any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError(archive)
            z.extractall(root / label)
    ds, ph, bp = [next((root / x).iterdir()) for x in ('ds', 'ph', 'bp')]
    original = root / 'original'
    for n, expected in {
        'X_bp.xlsx': '14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8',
        'X_nup.xlsx': '1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52',
    }.items():
        data = (original / n).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        assert (ph / 'input' / n).read_bytes() == data
        if n == 'X_bp.xlsx':
            assert (bp / n).read_bytes() == data
        (ds / 'input' / n).write_bytes(data)

    def command(name, work, *args):
        print('START', name, flush=True)
        with (outputs / (name + '.log')).open('w', encoding='utf8') as log:
            rc = subprocess.run([sys.executable, *map(str, args)], cwd=work, env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        summary['checks'][name] = rc
        print('FINISH', name, rc, flush=True)
        if rc:
            print((outputs / (name + '.log')).read_text()[-1500:], flush=True)
        return rc == 0

    if install:
        command('pip', root, '-m', 'pip', 'install', '--target', root/'packages',
                'numpy==2.3.5', 'scipy==1.17.0', 'matplotlib==3.10.8',
                'pandas>=2.2,<3', 'openpyxl==3.1.5')
        if (root/'packages').exists():
            env['PYTHONPATH'] = str(root/'packages')
    command('versions', root, '-c', 'import numpy,scipy,pandas,matplotlib; print(numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__)')

    def compare(reference, actual, names):
        print('COMPARE', reference.name, actual.name, len(names), flush=True)
        return [{'name': n, 'status': compare_file(reference / n, actual / n)} for n in names]

    fresh = outputs / 'ds'
    command('ds', ds, 'src/run_trace.py', '--input-dir', ds/'input', '--output-dir', fresh)
    command('phy', ds, 'src/run_physical.py', '--input-dir', ds/'input', '--output-dir', fresh/'results')
    command('ds_tests', ds, '-m', 'unittest', 'discover', '-s', 'tests', '-v')
    ds_names = [n.name for n in (ds/'results').iterdir() if n.name.startswith(('DS', 'PHY_'))
                and n.suffix in ('.csv','.json') and not n.name.startswith((
                    'DS01_сверка', 'DS05_Контроль', 'DS03_нулевая', 'PHY_Протокол'))]
    summary['ds_phy'] = compare(ds/'results', fresh/'results', sorted(ds_names))

    candidate_work = root/'candidates'
    (candidate_work/'src').mkdir(parents=True)
    (candidate_work/'input').symlink_to(ds/'input', target_is_directory=True)
    code = 'audit_candidates.py'
    (candidate_work/'src'/code).write_bytes((ds/'src'/code).read_bytes())
    command('candidates', candidate_work, 'src/'+code)
    names = ['Все_строки_и_флаги.csv','Кандидаты_по_строкам.csv','Приоритетные_120_строк.csv',
             'Реестр_сценарных_правил.csv','Сводка_по_условным_правилам.csv']
    summary['candidates'] = compare(ds/'results', candidate_work/'results', names)

    reference = ph/'results'
    local_reference = ph/'reference_results'
    reference.rename(local_reference)
    command('ph', ph, 'src/run_ph.py')
    command('ph_tests', ph, 'src/test_ph.py')
    summary['ph'] = compare(local_reference, reference, sorted(p.name for p in local_reference.iterdir() if p.is_file()))
    command('bp', bp, 'Аудит_X_bp_пять_выборок.py', '--input', original/'X_bp.xlsx',
            '--output', outputs/'bp', '--reader', 'xml')
    bp_names = sorted(p.name for p in bp.glob('*.csv') if p.name != 'Контроль_сверки_с_архивом.csv')
    summary['bp'] = compare(bp, outputs/'bp', bp_names)
    path = outputs/'Сверка_ноутбуков.json'
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print('SUMMARY', summary['checks'], flush=True)
    from collections import Counter
    for key in ('ds_phy','candidates','ph','bp'):
        print(key, dict(Counter(x['status'] for x in summary[key])), flush=True)
    return outputs

def compare_file(a, b):
    if not b.is_file():
        return 'missing'
    if a.read_bytes() == b.read_bytes():
        return 'byte_equal'
    if a.suffix != '.csv':
        return 'different'
    x,y = [list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig')))) for p in (a,b)]
    if not x or not y or x[0] != y[0] or len(x) != len(y):
        return 'different'
    for i,j in zip(x[1:], y[1:]):
        if len(i) != len(j):
            return 'different'
        for s,t in zip(i,j):
            if s == t:
                continue
            try:
                v,w = float(s),float(t)
                if (math.isnan(v) and math.isnan(w)) or math.isclose(v,w,abs_tol=1e-10,rel_tol=1e-10):
                    continue
            except ValueError:
                pass
            return 'different'
    return 'numeric_equal'
