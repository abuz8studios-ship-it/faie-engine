"""SAMPLE verifier outside the model workspace. Narrow pure-Python repair task.

Restricted AST is for this sample only, not a general Python security sandbox.
"""
import ast
from pathlib import Path
import random


def main():
    source = Path('solution.py').read_text(encoding='utf-8')
    assert len(source) <= 4000, 'code too large'
    tree = ast.parse(source)
    allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Call,
               ast.Name, ast.Load, ast.Store, ast.GeneratorExp, ast.comprehension,
               ast.Compare, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq,
               ast.Constant, ast.BinOp, ast.Add, ast.Sub, ast.IfExp, ast.For,
               ast.AugAssign, ast.Assign, ast.If, ast.UnaryOp, ast.USub, ast.Pass)
    nodes = list(ast.walk(tree))
    assert len(nodes) <= 150 and all(isinstance(n, allowed) for n in nodes), 'unsupported syntax in sample task'
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    fn = tree.body[0]
    assert fn.name == 'sum_positive' and not fn.decorator_list
    assert len(fn.args.args) == 1 and fn.args.args[0].arg == 'values'
    assert not (fn.args.defaults or fn.args.kw_defaults or fn.args.kwonlyargs or fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg)
    assert all(not isinstance(n, ast.Name) or not n.id.startswith('__') for n in nodes)
    assert all(not isinstance(n, ast.Call) or (isinstance(n.func, ast.Name) and n.func.id == 'sum'
               and len(n.args) == 1 and not n.keywords) for n in nodes), 'only sum calls permitted'
    assert all(not isinstance(n, ast.Constant) or type(n.value) is int for n in nodes)
    namespace = {'__builtins__': {}, 'sum': sum}
    exec(compile(tree, '<sample-solution>', 'exec'), namespace)
    function = namespace['sum_positive']
    cases = [[], [0], [-4, -1, 0], [1, 2, 3], [-5, 3, 0, 9, -7], [10**12, -10**12]]
    rng = random.Random(49163)
    cases += [[rng.randint(-100, 100) for _ in range(rng.randint(0, 24))] for _ in range(40)]
    for values in cases:
        before = list(values)
        expected = sum(v for v in values if v > 0)
        assert function(values) == expected, 'wrong sum for a held-out input'
        assert values == before, 'input mutated'
    print('SAMPLE_PASS 46 cases; pure function correctness only')


if __name__ == '__main__':
    main()
