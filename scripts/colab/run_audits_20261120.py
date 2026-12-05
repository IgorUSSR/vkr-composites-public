"""Повторить расчеты DS, PHY, PH01–PH12 и аудит пяти выборок X_bp."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2, copytree
from subprocess import run
import sys


from check_audits_20261120 import check_ph_inputs, compare_outputs
from run_stage4 import sha, verify_snapshot


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'audits/colab_20261120'
ENV = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')


def step(directory, *args):
    run([sys.executable, *args], cwd=directory, env=ENV, check=True)


def write_ph08_tail_summary(root):
    with (root/'ph/input/nup_original.csv').open(encoding='utf-8-sig') as file:
        rows = list(csv.reader(file))[1:]
    with (root/'ph/results/PH08_tails_full.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['angle','n','min_step','max_step','min_density','max_density','step_below_4','step_above_10',
                         'density_below_47','density_above_70','any_outside','both_in'])
        for angle in (0,90):
            group=[(float(r[2]),float(r[3])) for r in rows if float(r[0])>=40 and float(r[1])==angle]
            x,y=zip(*group)
            both=sum(4<=a<=10 and 47<=b<=70 for a,b in group)
            writer.writerow([angle,len(group),min(x),max(x),min(y),max(y),sum(a<4 for a in x),sum(a>10 for a in x),
                             sum(b<47 for b in y),sum(b>70 for b in y),len(group)-both,both])


def reproduce(destination, reference_zip, dictionary_source):
    verify_snapshot(ROOT, staged=True)
    snapshot_sha256 = sha(ROOT / 'SHA256SUMS.txt')
    expected_inputs = json.loads((ROOT / 'config/replay_inputs.json').read_text())['members']
    expected_reference = expected_inputs['research_reference.zip']
    if sha256(dictionary_source.read_bytes()).hexdigest() != expected_inputs['dictionary_source.txt']:
        raise ValueError('SHA-256 сведений об источнике словаря отличается')
    ENV['VKR_DICTIONARY_SOURCE'] = dictionary_source.read_text(encoding='utf-8').strip()
    if sha256(reference_zip.read_bytes()).hexdigest() != expected_reference:
        raise ValueError('SHA-256 пакета эталонов исследовательских расчетов отличается')
    hashes = json.loads((ROOT / 'config/source_hashes.json').read_text())
    for name, expected in hashes.items():
        if sha256((ROOT / 'data/raw' / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Изменен исходный файл {name}')

    ph_inputs = check_ph_inputs(SOURCE / 'ph/input', ROOT / 'data/raw',
                                SOURCE / 'ph_sources.json')
    copytree(SOURCE, destination)
    ds, ph, bp = (destination / name for name in ('ds', 'ph', 'bp'))
    (ds / 'input').mkdir()
    for name in hashes:
        for target in (ds / 'input', ph / 'input', bp):
            copy2(ROOT / 'data/raw' / name, target / name)

    step(ds, 'src/run_trace.py', '--input-dir', 'input', '--output-dir', 'results')
    step(ds, 'src/run_physical.py', '--input-dir', 'input', '--output-dir', 'results')
    step(ds, '-m', 'unittest', 'discover', '-s', 'tests', '-v')
    step(ds, 'src/make_auxiliary.py', '--input-dir', 'input', '--output-dir', 'results')
    step(ds, 'src/audit_candidates.py')
    step(ph, 'src/run_ph.py')
    step(ph, 'src/test_ph.py')
    write_ph08_tail_summary(destination)
    step(bp, 'Аудит_X_bp_пять_выборок.py', '--reader', 'xml', '--output', 'results')
    compare_outputs(destination, reference_zip, SOURCE / 'reference_files.csv',
                    snapshot_sha256, {'xlsx': hashes, 'ph': ph_inputs})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--reference-zip', type=Path, required=True)
    parser.add_argument('--dictionary-source', type=Path, required=True)
    args = parser.parse_args()
    if not args.reference_zip.is_file():
        parser.error(f'Не найден архив эталонов: {args.reference_zip}')
    reproduce(args.destination.resolve(), args.reference_zip.resolve(), args.dictionary_source.resolve())
