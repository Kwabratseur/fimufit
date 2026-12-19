"""! @brief Text based model definitions for MultiFitter.

A model is written as plain text, one equation per line, evaluated top to bottom
every timestep (exactly like lambdaDict):

    # heat flows (kW)
    Qtr   = (Tenv - Tobj) * 0.001 / $U
    Qsol  = Psol * 0.001
    Qel   = Pe * 0.001
    dTobj = (Qtr + Qsol + Qel) * dt / $C
    Tobj  = Tobj + dTobj

* ``$name``  a parameter that will be fitted
* ``*name``  a fixed constant (set once, never fitted)
* ``&C2_name``  a parameter or constant from case 2 (case-qualified reference)
* any other name is an input column from the data, ``dt``, or another equation.
  An equation may use its own name (``Tobj = Tobj + dTobj``): that is the value
  from the previous timestep, which is how states are written.

Expressions are parsed with :mod:`ast` and only a whitelist of syntax and
functions is allowed, so a model typed into the web UI cannot run arbitrary code.
``a if cond else b`` works, as do ``min``, ``max``, ``abs``, ``exp``, ``log``,
``sqrt``, ``sin``, ``cos``, ``tanh``, ``clip`` and ``pi``.

``compile_model(text)`` returns ``(lambdaMap, lambdaDict, info)`` which plug
straight into :class:`MultiFitter`.
"""
import ast
import math
import re

ALLOWED_FUNCS = {
    "abs": abs, "min": min, "max": max, "round": round,
    "exp": math.exp, "log": math.log, "log10": math.log10, "sqrt": math.sqrt,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "tanh": math.tanh,
    "atan": math.atan, "atan2": math.atan2, "floor": math.floor, "ceil": math.ceil,
    "clip": lambda x, lo, hi: lo if x < lo else hi if x > hi else x,
    "step": lambda x: 1.0 if x > 0 else 0.0,
}
ALLOWED_CONSTS = {"pi": math.pi, "e_": math.e, "sigma_sb": 5.670374419e-8}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
)

_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+?)\s*$")
_MARKED = re.compile(r"([$*])([A-Za-z_][A-Za-z0-9_]*)")
# Case-qualified references use a Python-safe placeholder internally.  The
# original &C2_name form is kept in args so the UI and MultiFitter can resolve it.
_CASE_REF = re.compile(r"&C(\d+)_([A-Za-z_][A-Za-z0-9_]*)")


class ModelError(ValueError):
    """Raised with a human readable message and the offending line number."""

    def __init__(self, message, line=None):
        self.line = line
        super().__init__(f"Line {line}: {message}" if line else message)


def _check_ast(tree, line_no):
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ModelError(f"'{type(node).__name__}' is not allowed in a model expression", line_no)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ModelError("only plain function calls such as exp(x) are allowed", line_no)
            if node.func.id not in ALLOWED_FUNCS:
                raise ModelError(f"unknown function '{node.func.id}'. Allowed: {', '.join(sorted(ALLOWED_FUNCS))}", line_no)
            if node.keywords:
                raise ModelError("keyword arguments are not supported", line_no)
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ModelError("only numbers are allowed as literals", line_no)


def parse_model(text):
    """! Parse model text into an ordered list of equations.

    @return list of dicts: {name, expr, args, safe_names, line, tree}.
    ``args`` keep $/*/& markers for the caller; ``safe_names`` are the valid
    Python identifiers used in the compiled expression.
    """
    equations = []
    seen = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _LINE.match(line)
        if not m:
            raise ModelError("expected 'name = expression'", line_no)
        name, expr = m.group(1), m.group(2)
        if name in seen:
            raise ModelError(f"'{name}' is defined twice", line_no)

        # Replace &C2_name with a valid identifier before AST parsing, while
        # retaining the original reference in args for case-aware resolution.
        case_marked = {}
        def replace_case(match):
            safe = f"__case_C{match.group(1)}_{match.group(2)}"
            case_marked[safe] = match.group(0)
            return safe
        expr = _CASE_REF.sub(replace_case, expr)

        marked = {}
        for mark, var in _MARKED.findall(expr):
            if var in marked and marked[var] != mark:
                raise ModelError(f"'{var}' is used both as $ and *", line_no)
            marked[var] = mark
        clean = _MARKED.sub(r"\2", expr)
        try:
            tree = ast.parse(clean, mode="eval")
        except SyntaxError as exc:
            raise ModelError(f"syntax error: {exc.msg}", line_no) from None
        _check_ast(tree, line_no)
        args, safe_names = [], []
        name_nodes = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name)),
                            key=lambda n: (n.lineno, n.col_offset))
        for node in name_nodes:  # source order, so parameters are listed as written
            if node.id in ALLOWED_FUNCS or node.id in ALLOWED_CONSTS:
                continue
            if node.id in case_marked:
                arg, safe = case_marked[node.id], node.id
            else:
                arg = (marked[node.id] + node.id) if node.id in marked else node.id
                safe = node.id
            if arg not in args:
                args.append(arg)
                safe_names.append(safe)
        equations.append({"name": name, "expr": clean, "args": args,
                          "safe_names": safe_names, "line": line_no, "tree": tree})
        seen.add(name)
    if not equations:
        raise ModelError("the model is empty; write at least one 'name = expression' line")
    return equations


def _make_func(eq):
    names = eq.get("safe_names") or [a.lstrip("$*") for a in eq["args"]]
    code = compile(eq["tree"], f"<model line {eq['line']}>", "eval")
    env = {"__builtins__": {}}
    env.update(ALLOWED_FUNCS)
    env.update(ALLOWED_CONSTS)

    def fn(*values):
        return eval(code, env, dict(zip(names, values)))  # noqa: S307 - AST whitelisted above

    fn.__name__ = eq["name"]
    return fn


def compile_model(text):
    """! Compile model text into (lambdaMap, lambdaDict, info).

    info = {"fit": [...], "fixed": [...], "inputs": [...], "outputs": [...],
            "states": [...], "edges": [(src, dst), ...], "case_refs": [...]}
    Case-qualified references (&C2_name) are metadata, not data inputs.
    """
    eqs = parse_model(text)
    lambdaMap, lambdaDict = {}, {}
    fit, fixed, inputs, edges, case_refs = [], [], [], [], []
    outputs = [e["name"] for e in eqs]
    states = []
    for eq in eqs:
        lambdaMap[eq["name"]] = eq["args"]
        lambdaDict[eq["name"]] = _make_func(eq)
        for a in eq["args"]:
            if a.startswith("&"):
                if a not in case_refs:
                    case_refs.append(a)
                bare = a
            else:
                bare = a.lstrip("$*")
                if a.startswith("$"):
                    if bare not in fit:
                        fit.append(bare)
                elif a.startswith("*"):
                    if bare not in fixed:
                        fixed.append(bare)
                elif bare not in outputs and bare not in inputs:
                    inputs.append(bare)
                if bare == eq["name"] and bare not in states:
                    states.append(bare)
            edges.append((bare, eq["name"]))
    clash = set(fit + fixed) & set(outputs + inputs)
    if clash:
        raise ModelError(f"{', '.join(sorted(clash))} is used both as parameter and as variable")
    info = {"fit": fit, "fixed": fixed, "inputs": inputs, "outputs": outputs,
            "states": states, "edges": edges, "case_refs": case_refs}
    return lambdaMap, lambdaDict, info


EXAMPLE_MODEL = """# Single-zone thermal model (the README test case)
# $ = fit this parameter, * = fixed constant, other names = data columns
Qtr   = (Tenv - Tobj) * 0.001 / $U      # heat loss through the envelope
Qsol  = Psol * 0.001                    # solar gain
Qel   = Pe * 0.001                      # electric heating
dTobj = (Qtr + Qsol + Qel) * dt / $C    # temperature change this step
Tobj  = Tobj + dTobj                    # state: previous value + change
"""
