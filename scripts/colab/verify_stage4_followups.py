"""Проверка нулевой строки и эксперимента с 1000 парами из фиксированного Git-коммита.

Расчеты запускаются в новых каталогах, эталонные CSV используются только
после их завершения. Исторический эталон: Colab 21.11.2026, ddcb046.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


HASHES = {
    "X_bp.xlsx": "14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8",
    "X_nup.xlsx": "1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52",
}
REF_SHA = "e732cdfb4992d65211d5ec5adf59ae042d8bd55faee2e68a14c0f803131a110a"
ZERO_SHA = "72413fc9d5dfdab79c825a2f1182da2991cc966b87df273f9aae60c203d11704"
NOTEBOOKS = {
    "22_1": "ВКР_Пункт_22.1_Нулевая_строка_X_nup_ред1.0.ipynb",
    "pairs": "ВКР_Эксперимент_1000_пар_ред1.0.ipynb",
}
CODE_SHA = {
    "22_1": "ebd6dc9df98e2774866417d84048c59415e33f03a64d8c5b5e53becacb62e315",
    "pairs": "e2e2918b20842fe81d0457b6c7a96bbc8853522d58919011a67af1c406962754",
}
TOLERANCE = 1e-8


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def notebook_source(path, label):
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    require(len(cells) >= 4, f"Нет расчетных ячеек: {path}")
    code_sha = sha("\0".join(cells).encode("utf-8"))
    require(code_sha == CODE_SHA[label], f"Код {label} отличается от проверенного")
    source = "\n\n".join(f"print('Ячейка {i}', flush=True)\n{s}" for i, s in enumerate(cells, 1))
    return source + "\n", code_sha


def run(label, notebooks, folder, root):
    source, code_sha = notebook_source(notebooks / NOTEBOOKS[label], label)
    if label == "22_1":
        (folder / "22_1_baseline.csv").write_bytes((notebooks.parent / "reference/22_1_baseline.csv").read_bytes())
    program = folder / "_run_original_cells.py"
    program.write_text(source, encoding="utf-8")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONHASHSEED="0")
    with (root / (label + ".log")).open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-u", str(program)], cwd=folder,
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"Ошибка {label}, код {result.returncode}; см. журнал")
    return code_sha


def compare_csv(generated, expected, filename):
    import numpy as np
    import pandas as pd
    a = pd.read_csv(io.BytesIO(generated), float_precision="round_trip")
    b = pd.read_csv(io.BytesIO(expected), float_precision="round_trip")
    require(a.shape == b.shape and list(a.columns) == list(b.columns), f"Схема: {filename}")
    require(a.dtypes.equals(b.dtypes), f"Типы колонок различаются: {filename}")
    max_delta = 0.0
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_float_dtype(x):
            left = x.to_numpy(dtype=float)
            right = y.to_numpy(dtype=float)
            require(np.isclose(left, right, atol=TOLERANCE, rtol=TOLERANCE,
                               equal_nan=True).all(), f"Расхождение: {filename}, {col}")
            diffs = np.abs(left - right)
            if np.isfinite(diffs).any():
                max_delta = max(max_delta, float(np.nanmax(diffs)))
        else:
            require(x.equals(y), f"Значения различаются: {filename}, {col}")
    return {"rows": len(a), "byte_equal": generated == expected, "max_abs": max_delta}


def verify_zero(work, reference):
    name = "Сравнение_сценариев_X_nup_Colab_ред1.0.csv"
    actual = (work / "results_22_1" / name).read_bytes()
    previous = reference.read("22_1/results_22_1/" + name)
    require(sha(actual) == sha(previous) == ZERO_SHA, "22.1: CSV не совпал побайтно")
    result = compare_csv(actual, previous, name)
    report = json.loads((work/"results_22_1"/"Протокол_22.1_ред1.0.json").read_text())
    require(result["rows"] == 96 and report["status"] == "OK"
            and report["a_wins"] == 24, "22.1: нарушены контрольные условия")
    return {"csv": result, "sha256": ZERO_SHA, "a_wins": 24}


def prepare_source(source_zip, folder):
    result = {}
    with ZipFile(source_zip) as z:
        members = {Path(n).name: n for n in z.namelist()}
        for name, expected in HASHES.items():
            require(name in members, f"Отсутствует {name}")
            contents = z.read(members[name])
            require(sha(contents) == expected, f"SHA-256 отличается: {name}")
            path = folder / "data" / "raw" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
            result[name] = expected
    return result


def independent_pairs(folder):
    import numpy as np
    import pandas as pd
    oof = pd.read_csv(folder/"прогнозы_OOF.csv", float_precision="round_trip")
    folds = pd.read_csv(folder/"метрики_по_блокам.csv", float_precision="round_trip")
    repeats = pd.read_csv(folder/"метрики_по_повторам.csv", float_precision="round_trip")
    pairs = pd.read_csv(folder/"пары_индексов.csv")
    require((len(oof), len(folds), len(repeats), len(pairs))
            == (66000, 660, 66, 1000), "Неверная размерность результатов")
    require(np.array_equal(pairs.index_bp, np.arange(23, 1023))
            and np.array_equal(pairs.index_nup, np.arange(40, 1040)),
            "Неверное позиционное соединение")
    require((oof.index_nup - oof.index_bp == 17).all(), "Неверные индексы OOF")
    require(np.isfinite(oof[["actual", "prediction"]].to_numpy()).all(), "NaN или inf")
    keys = ["task", "model", "seed"]
    n_repeats = n_folds = n_constants = 0
    for combo, data in oof.groupby(keys, sort=False):
        require(len(data) == 1000 and data.index_bp.nunique() == 1000,
                f"Неполная OOF-выборка: {combo}")
        selection = (repeats[keys] == pd.Series(combo, index=keys)).all(axis=1)
        selected = repeats[selection]
        require(len(selected) == 1, f"Отсутствует повтор {combo}")
        rmse = np.sqrt(np.mean(np.square(data.actual - data.prediction)))
        require(np.isclose(rmse, selected.RMSE.iloc[0], rtol=1e-10, atol=1e-10),
                f"Расхождение RMSE по повтору {combo}")
        n_repeats += 1
        for fold, test in data.groupby("fold"):
            mask = (folds[keys] == pd.Series(combo, index=keys)).all(axis=1)
            selected_fold = folds[mask & (folds.fold == fold)]
            require(len(selected_fold) == 1 and len(test) == int(selected_fold.n.iloc[0]),
                    f"Расхождение по составу блока {combo}/{fold}")
            fold_rmse = np.sqrt(np.mean(np.square(test.actual - test.prediction)))
            require(np.isclose(fold_rmse, selected_fold.RMSE.iloc[0],
                               rtol=1e-10, atol=1e-10),
                    f"RMSE блока {combo}/{fold}")
            n_folds += 1
            if combo[1] in ("mean", "median"):
                train = data[~data.index_bp.isin(test.index_bp)].actual.to_numpy()
                value = float(np.mean(train) if combo[1] == "mean" else np.median(train))
                require(np.allclose(test.prediction.to_numpy(), value,
                                    rtol=1e-10, atol=1e-10),
                        f"Baseline использовал неправильный train: {combo}/{fold}")
                n_constants += 1
    require((n_repeats, n_folds, n_constants) == (66, 660, 180),
            "Независимая проверка неполная")
    return {"oof": 66000, "repeats": n_repeats,
            "folds": n_folds, "train_constants": n_constants}


def verify_pairs(work, reference):
    names = ["пары_индексов.csv", "итоговые_метрики.csv", "метрики_по_блокам.csv",
             "прогнозы_OOF.csv", "метрики_по_повторам.csv", "описательные_константы.csv"]
    results = {}
    for name in names:
        results[name] = compare_csv((work/name).read_bytes(), reference.read("pairs/" + name), name)
    require(results["пары_индексов.csv"]["byte_equal"], "Пары должны совпасть побайтно")
    return {"csv": results, "independent": independent_pairs(work)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks-dir", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--reference-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only", choices=["22_1", "pairs", "all"], default="all")
    a = parser.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    require(sha(a.reference_archive.read_bytes()) == REF_SHA,
            "SHA-256 пакета выбранных эталонов отличается")
    receipt = {"status": "started", "historical_commit":
               "ddcb046de0a6ee0a12d61e85ace7d5d5347bdae4",
               "reference_sha256": REF_SHA, "python": sys.version.split()[0], "checks": {}}
    try:
        with ZipFile(a.reference_archive) as reference:
            for label in (["22_1", "pairs"] if a.only == "all" else [a.only]):
                folder = a.output_dir / label
                folder.mkdir()
                receipt["inputs"] = prepare_source(a.source_archive, folder)
                if label == "22_1":
                    (folder / "X_nup.xlsx").write_bytes((folder / "data/raw/X_nup.xlsx").read_bytes())
                code_sha = run(label, a.notebooks_dir, folder, a.output_dir)
                result = verify_zero(folder, reference) if label == "22_1" else verify_pairs(folder, reference)
                receipt["checks"][label] = {"status": "passed", "code_sha256": code_sha, **result}
        receipt["status"] = "passed"
    except Exception as e:
        receipt["status"] = "failed"
        receipt["error"] = repr(e)
        raise
    finally:
        (a.output_dir/"acceptance_receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "checks": list(receipt["checks"]),
                          "error": receipt.get("error")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
