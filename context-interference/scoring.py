"""Pre-specified scoring of generated text. Only bounded rational arithmetic."""
import ast,re
from fractions import Fraction as F
import operator as op

OPS={ast.Add:op.add,ast.Sub:op.sub,ast.Mult:op.mul,ast.Div:op.truediv}
def safe(node):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):
        return F(str(node.value))
    if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.USub,ast.UAdd):
        return (-1 if type(node.op)==ast.USub else 1)*safe(node.operand)
    if isinstance(node,ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe(node.left),safe(node.right))
    raise ValueError("disallowed")

def score(text,d):
    line=text.partition("\n")[0].strip()
    expr=line.partition("=")[0].strip()
    value=tree=None
    if len(expr)<=160 and re.fullmatch(r"[0-9 +*/.()\-]+",expr) and not re.search(r"\.[0-9]{7}|[0-9]{10}",expr):
        try:
            parsed=ast.parse(expr,mode="eval").body
            value=safe(parsed)
            tree=ast.dump(parsed)
        except (ValueError,ZeroDivisionError,OverflowError,SyntaxError,RecursionError):
            pass
    return dict(valid=int(value is not None),hit=int(value==d["gold"]),foil=int(value==d["foil"]),
                strict=int(value is not None and "=" not in line),tree=tree,
                value=str(value) if value is not None else None)
