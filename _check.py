import json, ast, sys
sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('docbench_e2e.ipynb', encoding='utf-8'))
errors = []
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        try:
            ast.parse(src)
        except SyntaxError as e:
            errors.append(f'Cell {i}: {e}')
n_code = sum(1 for c in nb['cells'] if c['cell_type'] == 'code')
if errors:
    for e in errors: print(e)
else:
    print(f'All {n_code} code cells: no syntax errors')
