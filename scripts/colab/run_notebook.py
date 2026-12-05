from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys
import traceback

source, target = map(Path, sys.argv[1:])
book = json.loads(source.read_bytes())
scope = {'__name__': '__main__'}
for cell in book['cells']:
    if cell['cell_type'] == 'code':
        cell.update(execution_count=None, outputs=[])
count = 0
try:
    for position, cell in enumerate(book['cells'], 1):
        if cell['cell_type'] != 'code':
            continue
        count += 1
        cell['execution_count'] = count
        print(f'Ячейка {position}', flush=True)
        stdout, stderr = StringIO(), StringIO()
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exec(compile(''.join(cell['source']), f'{source.name}:{position}', 'exec'), scope)
        finally:
            for name, stream in [('stdout', stdout), ('stderr', stderr)]:
                content = stream.getvalue()
                if content:
                    cell['outputs'].append(dict(output_type='stream', name=name, text=content))
                    print(content, end='', flush=True)
except Exception as error:
    cell['outputs'].append(dict(output_type='error', ename=type(error).__name__,
                                evalue=str(error), traceback=traceback.format_exc().splitlines()))
    raise
finally:
    target.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding='utf-8')
