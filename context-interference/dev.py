"""Development-only smoke questions. Outputs are excluded from all study estimates."""
from engine import Engine
from pathlib import Path
import sys,json
DEV=[
    "Amy has 5 crates of 7 apples each. Amy gives 3 apples to Luke. How many apples does Amy have now?",
    "Amy has 5 crates of 7 apples each. Luke gives 3 apples to Amy. How many apples does Amy have now?",
    "Jo has 14 marbles. Jo gets 6 marbles from Tim. Jo splits the marbles equally among 4 cups. How many marbles are in each cup?",
    "Jo has 14 marbles. Tim gets 6 marbles from Jo. Jo splits the marbles equally among 4 cups. How many marbles are in each cup?"]
if __name__=='__main__':
    model,path,out=sys.argv[1:]
    net=Engine(model,path)
    with open(out,"x",encoding="utf8") as f:
        print(json.dumps(net.meta),file=f,flush=True)
        for i,q in enumerate(DEV):
            for a in ("solo","foil"):
                s=("REFERENCE: "+DEV[i^1]+"\n" if a=="foil" else "")+"TARGET: "+q
                r=net.ask(s)
                print(json.dumps(r),file=f,flush=True)
                print(i,a,len(r["ids"]),repr(r["text"]),round(r["seconds"],2),flush=True)
    net.close()
