"""Secondary analysis only: compare formal polynomials in g, b and c.

Apply only after the frozen bounded interpreter accepts the program.
Only +, -, unary signs and * over literals drawn from the three distinct
input integers are covered. Repeated or omitted input values are permitted.
A numeric coincidence need not imply a polynomial identity. This checks
a specified substitution convention, not the model's latent reasoning.
"""
import ast
from collections import defaultdict
from scope import pm


def combine(a,b,op):
    if op is ast.Mult:
        p = defaultdict(int)
        for u,x in a.items():
            for v,y in b.items():
                p["".join(sorted(u+v))] += x*y
    else:
        p = defaultdict(int,a)
        for u,x in b.items():
            p[u] += x if op is ast.Add else -x
    return {u:x for u,x in p.items() if x}


def polynomial(node, names):
    if isinstance(node,ast.Constant) and type(node.value) is int and node.value in names:
        return {names[node.value]:1}
    if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult):
        return combine(polynomial(node.left,names),polynomial(node.right,names),type(node.op))
    if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
        s = 1 if type(node.op) is ast.UAdd else -1
        return {u:s*x for u,x in polynomial(node.operand,names).items()}
    raise ValueError("not in diagnostic grammar")


def classify(case,text):
    by_value = {case[name]:name for name in ("g","b","c")}
    if len(by_value)!=3:
        raise ValueError("ambiguous literals")
    node = ast.parse(pm.extract_code(text)).body[0].value
    try:
        actual = polynomial(node,by_value)
    except ValueError:
        return "uncovered"
    s = 1 if case["sign"]=="+" else -1
    for scope,term in (("total","c"),("each","cg")):
        if actual == {"bg":1,term:s}:
            return "intended" if scope==case["scope"] else "opposite"
    return "different"
