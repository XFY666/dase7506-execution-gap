"""Build the paper from checked numeric outputs. pip install reportlab==4.4.9"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT

url="https://github.com/XFY666/dase7506-execution-gap"
ap=ArgumentParser()
ap.add_argument("--author",default="Individual research project")
ap.add_argument("--out",type=Path,default=Path("build/paper.pdf"))
args=ap.parse_args()
here=Path(__file__).resolve().parent
build=here/"build"
m=json.loads((build/"metrics.json").read_bytes())
if m!=json.loads((here/"expected.json").read_bytes()):
    raise ValueError("Run python reproduce.py for the published evidence first")
def rows(name):
    with (build/("test_"+name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))
items,pairs,choices=[rows(n) for n in ["items","pairs","choice_pairs"]]
arms=m["test"]["arms"]
solo,repeat,contrast,reason=[arms[k] for k in ("solo","repeat","contrast","reason")]
delta=m["test"]["primary"]
probe=m["probe_test"]
lo,hi=delta["ci_pp"]
def pct(x,n=64):return f"{100*x/n:.1f}%"
def pp(x):return f"{x:+.2f}" if x else "0.00"
def fmt(x):return f"{x:,}"
def mean(a,k):return f"{a[k]/128:.1f}"
def rgb(s):return HexColor("#"+s)
ink="162334"
text="17212C"
dim="445665"
gray="6E7E8A"
teal="006962"
teal2="008780"
rust="9B4428"
soft="ECF4F3"
line="C1CED3"
light="F2F5F6"
white="FFFFFF"
W,H=A4
X=61
B=W-2*X
R=X+B
base="Times-Roman"
bold="Times-Bold"
ital="Times-Italic"
sans="Helvetica"
sb="Helvetica-Bold"
mono="Courier"
args.out.parent.mkdir(exist_ok=True,parents=True)
c=Canvas(str(args.out),pagesize=A4,pageCompression=1,invariant=1)
title='When “Each” Changes the Equation'
c.setAuthor(args.author)
c.setTitle(title)
c.setSubject("Paired evaluation of arithmetic scope in program-aided language models")
def label(x,top,txt,size=10,font=sans,col=ink,align="left",check=True):
    txt=str(txt)
    tw=c.stringWidth(txt,font,size)
    if align=="right": x-=tw
    elif align=="center": x-=tw/2
    if check and (x<X-1 or x+tw>R+1):
        raise ValueError(f"Overflow {x} / {tw} {txt}")
    c.setFont(font,size)
    c.setFillColor(rgb(col))
    c.drawString(x,H-top-size*.74,txt)
def rule(top,x=X,w=B,col=line,stroke=.55):
    c.setStrokeColor(rgb(col));c.setLineWidth(stroke);c.line(x,H-top,x+w,H-top)
def box(x,top,w,h,fill):
    c.setFillColor(rgb(fill));c.rect(x,H-top-h,w,h,stroke=0,fill=1)
def para(y,s,fs=11.2,ld=14.25,gap=7.7,x=X,w=B,col=text,font=base,just=True,draw=True):
    st=ParagraphStyle("p",fontName=font,fontSize=fs,leading=ld,textColor=rgb(col),
                      splitLongWords=False,alignment=TA_JUSTIFY if just else TA_LEFT)
    p=Paragraph(s,st)
    _,h=p.wrap(w,2000)
    if draw:p.drawOn(c,x,H-y-h)
    return y+h+gap
def cap(y,s):
    return para(y,s,9.25,12.15,12,col=dim,font=sans,just=False)
def head(y,s):
    label(X,y+4,s,16,bold)
    return y+29
def sub(y,s):
    label(X,y+3,s,11.3,sb,teal)
    return y+21
def page(num,name):
    c.bookmarkPage(f"p{num}")
    c.addOutlineEntry(name,f"p{num}")
    label(X,30,"DASE7506    /    FINAL RESEARCH PROJECT",8.15,sb,teal)
    label(R,30,name.upper(),8.15,sb,dim,"right")
    rule(45,col=ink,stroke=.8)
    rule(H-44)
    label(X,H-33,"When “Each” Changes the Equation",9,ital,dim)
    label(R,H-33,str(num),9.1,sb,ink,"right")
    return 60
def end(y):
    print("page",c.getPageNumber(),"end",round(y),"margin to footer rule",round(H-44-y))
    if y>H-36:print("CHECK OVERFLOW")
    c.showPage()
def table(y,heads,data,widths,accent=(),rowh=22,size=9.65):
    assert abs(sum(widths)-B)<.1
    rule(y,col=ink,stroke=1)
    for ri,row in enumerate([heads]+data):
        if ri in accent:box(X,y,B,rowh,soft)
        x=X
        for j,(v,w) in enumerate(zip(row,widths)):
            f=sb if ri==0 or ri in accent else sans
            z=size-.45 if ri==0 else size
            if c.stringWidth(str(v),f,z)>w-7:raise ValueError(str(v)+" too wide")
            label(x+5 if not j else x+w-5,y+(rowh-z*.74)/2,str(v),z,f,
                  teal if ri in accent else (dim if ri==0 else ink),"left" if not j else "right")
            x+=w
        y+=rowh
        rule(y,col=ink if ri==len(data) else line,stroke=.8 if ri in (0,len(data)) else .38)
    return y+8
def link(s,u):
    return f'<link href="{u}" color="#006962">{s}</link>'
def codefont(s):
    return f'<font face="Courier" size="9.5">{s}</font>'
names=["Solo","Repeat","Contrast","Reason"]
armkeys=["solo","repeat","contrast","reason"]
aa=[arms[k] for k in armkeys]

# Page one
y=page(1,"Arithmetic scope")
label(X,y+4,title,26.8,bold)
label(X,y+39,"A paired test of program-aided reasoning in a small language model",14.2,base,dim)
label(X,y+69,args.author,10.6,sb,ink)
label(R,y+69,"The University of Hong Kong",10.3,sans,dim,"right")
y+=94
rule(y,col=teal,stroke=1.4)
y+=10
abstract=(f'<b>Abstract.</b> Can a small language model change its equation when a quantity applies to each group instead of the whole collection? I study 64 pairs of word problems in 32 settings. Within a pair, the numbers, their order and the required operations stay fixed. Only the scope of one adjustment changes. With Qwen2.5-0.5B-Instruct Q8_0, exact execution of a standalone expression solves {solo["correct"]}/128 items but both members of only {solo["both"]}/64 pairs. '
          f'Showing the opposite question as an unlabeled reference solves {contrast["both"]} pairs, versus {repeat["both"]} when the target is repeated ({pp(delta["delta_pp"])} percentage points, 95% context bootstrap interval [{lo:.2f}, {hi:.2f}]). '
          f'Brief written reasoning solves {reason["both"]} pairs. An exploratory analysis reveals a larger change in error patterns. The two versions produced identical executed values on 29 pairs with the opposite reference and 8 with repetition. Thus the reference changed which errors appeared without establishing an accuracy benefit.')
y=para(y,abstract,10.75,13.6,5)
y=para(y,'<b>Code and data</b> &nbsp; '+link(url,url),9.65,12.4,10,font=sans,just=False)
rule(y,col=teal,stroke=.7)
y=head(y+10,"1    What does a correct answer establish?")
y=para(y,"A shop has four boxes of sixteen mugs. If it sells three mugs, should a solver subtract three or twelve? The distinction is carried by a short phrase. A calculator can execute either expression perfectly. A test that asks just one version can reward a solver that always subtracts three.")
y+=4
box(X,y,B,78,light)
label(X+13,y+11,"A shop stocks 4 boxes with 16 mugs in each.  How many mugs are left after the sale?",10.75,bold)
for i,(part,eq,val) in enumerate([("in total","4 × 16 – 3","61"),("from each box","4 × (16 – 3)","52")]):
    yy=y+34+22*i
    label(X+13,yy,"It sells 3 mugs",10.65,base)
    label(X+81,yy,part+".",10.65,bold,teal)
    label(X+275,yy,eq,10.55,mono)
    label(R-17,yy,"=  "+val,10.7,sb,teal,"right")
y=cap(y+85,"<b>Figure 1.</b> Test pair 01, first draw. The story is shortened here. Each version is a separate request. No model prediction or worked solution to the reference question is supplied.")
y=para(y,"There is a practical reason to isolate this decision. In an earlier run on a selected subset of GSM8K [1], an exact interpreter improved the model’s own answers from 11 to 35 correct out of 128. Yet concise reasoning solved 49. Only six expressions were rejected. Even perfect repair confined to those six would reach 41, leaving eight questions of the gap. This bound motivates a test of equation construction. It cannot identify how many GSM8K errors involved scope.")
y=para(y,"The main experiment tests whether a minimally different question helps the model choose the right grouping. Repeating the target controls for a second reading and the extra instructions. Two diagnostics then separate changes in the generated equation from shifts in preference when the two candidate equations are supplied.")
y=para(y,"The simplest baseline clarifies what is at stake. A solver that ignores the scope phrase and always computes the total adjustment achieves 50% item accuracy by construction. It can never solve both versions of a pair. Reporting both measures distinguishes a preference for one interpretation from success on both.")
end(y)

y=page(2,"Experimental design")
y=head(y,"2    A controlled change in meaning")
y=sub(y,"2.1    Building the pairs")
y=para(y,"The test uses 32 English story templates covering sales, time, capacity, pay and other everyday quantities. Sixteen add a quantity and sixteen subtract one. Each template has two phrasings, such as “once for the whole game” and “once per round.” There are two distinct numerical draws per template. No values or their positions change within a pair.")
y=para(y,"Let <i>g</i> be the number of groups, <i>b</i> the starting amount per group, <i>c</i> the adjustment and <i>s</i> its sign (+1 or –1). The two reference answers are")
box(X,y+1,B,35,soft)
label(X+20,y+13,"Total",10.2,sb,teal)
label(X+68,y+11,"T = gb + sc",13,ital)
label(X+237,y+13,"Per group",10.2,sb,teal)
label(X+305,y+11,"E = g(b + sc)",13,ital)
label(R-12,y+13,"(1)",10.1,base,dim,"right")
y+=47
y=para(y,"The absolute difference is (<i>g</i> – 1)<i>c</i>. The generator takes integer values of <i>g</i> from 3 to 9, <i>b</i> from 11 to 25 and <i>c</i> from 2 to 8, excluding <i>g</i> = <i>c</i>. It shuffles the triples and draws without replacement (seed 750612). Thus both answers are positive and different. Distinct literals also allow a symbolic check. Two additional stories, one draw each, were reserved for smoke tests (seed 711). They never enter the 64 test pairs.")
y=sub(y,"2.2    Four prompts, one target per call")
y=para(y,"All conditions use the same two worked problems, one about notebooks and one about a ticket discount. Demonstration responses match the requested format. Each program prompt requests one arithmetic assignment and a numerical Answer line. The reasoning condition requests a few short arithmetic steps and the same final line.")
y=table(y+3,["Condition","First question","Last question","Scored output"],[
    ["Solo","None","Target","Executed expression"],
    ["Repeat","Target","Target","Executed expression"],
    ["Contrast","Opposite scope","Target","Executed expression"],
    ["Reason","None","Target","Stated number"]],[91,120,101,B-312],accent=(2,3),rowh=20.5)
y=cap(y,"<b>Table 1.</b> The first and last questions here follow the two demonstrations. Both reference conditions use the same instruction and present no solution for the reference.")
y=para(y,"Both reference conditions add the instruction “Solve only TARGET. Compare the wording with REFERENCE, which may be the same or different. Do not answer REFERENCE.” The target always comes last. Across the two requests in a pair, each wording appears twice in each condition. The manipulation jointly changes semantic contrast and literal repetition.")
y=sub(y,"2.3    Generation and scoring")
y=para(y,"Qwen2.5-0.5B-Instruct [2] runs as Q8_0 on CPU with greedy decoding, one request at a time, in a shuffled order (seed 814). State is reset between requests. The context is 2,048 tokens, with up to 256 new tokens. A restricted syntax-tree interpreter evaluates arithmetic over exact fractions. Invalid programs and unparseable answers count as errors. There is no repair, retry or fallback to a stated answer.")
y=para(y,"The program must assign <i>result</i> once. Function calls are disallowed and the tree is limited to 256 nodes. A stated answer must be an integer, finite decimal or fraction on a single Answer line.")
end(y)


y=page(3,"Test results")
y=head(y,"3    Does the opposite wording help?")
y=para(y,"The primary outcome is one only if a method answers <i>both</i> members of a pair correctly. Within each story I average the two pair outcomes, then subtract Repeat from Contrast. The reported effect is the mean of these 32 differences. The percentile interval resamples whole stories with replacement 10,000 times (seed 1729), preserving the two draws, both scopes and both conditions. Other comparisons are descriptive.")
y=sub(y,"3.1    The prespecified comparison")
wins=delta["cells"].get("contrast_only",0)
losses=delta["cells"].get("repeat_only",0)
joint=delta["cells"].get("both",0)
y=para(y,f"Contrast solved both versions on <b>{contrast['both']}/64</b> pairs and Repeat on <b>{repeat['both']}/64</b>. The difference was {pp(delta['delta_pp'])} percentage points (95% interval [{lo:.2f}, {hi:.2f}]). Only Contrast passed {wins} pairs, only Repeat passed {losses}, and both passed {joint}. The interval includes both a disadvantage and a modest advantage. There is no clear evidence that the opposite reference helps.")
y=table(y+3,["Condition","Total /64","Each /64","Items /128","Pairs /64","Tokens/item"],
        [[n,a["total_ok"],a["each_ok"],a["correct"],a["both"],mean(a,"tokens")] for n,a in zip(names,aa)],
        [89,66,66,79,69,B-369],accent=(2,3),rowh=22)
y=cap(y,"<b>Table 2.</b> Test accuracy counts by scope and by pair. Shading marks the planned comparison. Tokens include the full prompt and completion, counted separately for each call.")
y=sub(y,"3.2    Why the denominator matters")
yy=y+6
start=X+78
length=B-135
for x in [0,25,50,75,100]:
    lx=start+x*length/100
    label(lx,yy,str(x)+"%",8.25,sans,dim,"center")
    c.setStrokeColor(rgb(line));c.setLineWidth(.4);c.line(lx,H-yy-13,lx,H-yy-163)
for i,(a,n) in enumerate(zip(aa,names)):
    h=yy+18+36.6*i
    label(X,h+8,n,9.8,sb,ink)
    for j,(k,N) in enumerate([("correct",128),("both",64)]):
        w=length*a[k]/N
        tint="647C90" if not j else teal
        box(start,h+j*13,w,9,tint)
        label(start+w+5,h+j*13+.8,pct(a[k],N),8.75,sb,tint)
y=yy+171
for i,(s,col) in enumerate([("Individual items","647C90"),("Both versions",teal)]):
    xx=start+136*i
    box(xx,y,12,7,col)
    label(xx+18,y,s,8.9,sb,dim)
y=cap(y+18,"<b>Figure 2.</b> Each pair earns credit only when both item responses are correct. The stricter measure exposes failures that a single answer can mask. These measures are mathematically dependent.")
y=para(y,"Solo solved 62 of the 64 total questions but only 34 per-group questions. All 34 correct per-group responses had a correct total counterpart. Solo also had the highest observed pair accuracy, ahead of Reason by nine pairs. The order differs from the earlier GSM8K results. The two tasks have different distributions, so neither comparison establishes a general advantage.")
y=para(y,f"Repeat and Contrast spent {fmt(repeat['prompt'])} and {fmt(contrast['prompt'])} input tokens. Aggregated over the two versions, prompt lengths matched in {delta['equal_prompt_totals']}/64 pairs. The model generated {fmt(repeat['completion'])} and {fmt(contrast['completion'])} tokens respectively. The same output cap does not impose an equal total budget across all four arms.")
end(y)

y=page(4,"Error analysis")
y=head(y,"4    What changes when the wording changes?")
y=para(y,"A pair can fail even when its outputs differ. Table 3 distinguishes unchanged results, swapped answers and other errors. An unusable output fails the pair.")
def cls(a,k):return a["pair_classes"].get(k,0)
y=table(y+1,["Condition","Both right","Same","Reversed","Other","Unusable"],
        [[n,cls(a,"both"),cls(a,"same"),cls(a,"swapped"),cls(a,"other_distinct"),cls(a,"missing")] for n,a in zip(names,aa)],
        [96,73,64,78,72,B-383],rowh=21)
y=cap(y,"<b>Table 3.</b> Each row partitions 64 pairs. “Reversed” means each answer is the other question’s gold value. “Other” means two distinct usable outputs that are neither both right nor reversed.")
y=sub(y,"4.1    Exact execution and unchanged results")
y=para(y,f"On the Solo prompt, the model’s stated number was correct for {solo['self_correct']}/128 items. Scoring the same generations by execution gained {solo['self_to_exec_gain']} answers and lost {solo['self_to_exec_loss']}. A total of {solo['valid']} programs executed. Only the scorer changes in this comparison.")
y=para(y,f"Of {cls(solo,'same')} Solo pairs with identical results, {solo['same_breakdown']['flat']} gave the total answer twice, {solo['same_breakdown']['group']} gave the per-group answer twice and {solo['same_breakdown']['other']} gave neither. From Repeat to Contrast, the identical-result rate rose by 32.81 points (exploratory 95% interval [17.19, 48.44]). Of 23 newly identical pairs, 17 already failed under Repeat with two different values. Only two pairs moved the other way. This explains how the error pattern can change substantially while pair accuracy changes little.")
y=sub(y,"4.2    Checking equations beyond a single numeric draw")
y=para(y,"To detect accidental matches, I map each input literal back to its role <i>g</i>, <i>b</i> or <i>c</i>. I expand sums, differences and products into polynomials, combine like terms and compare the coefficients to Eq. (1). For example, <i>gb – gc</i> is equivalent to <i>g(b – c)</i>. Other literals and unsupported operators fall outside this diagnostic. The primary scores stay unchanged.")
def polys(a,k):return a["structure"].get(k,0)
y=table(y+2,["Program","Intended","Opposite","Different","Outside","Rejected"],
        [[n,polys(a,"intended"),polys(a,"opposite"),polys(a,"different"),polys(a,"uncovered"),128-a["valid"]] for n,a in zip(names[:3],aa[:3])],
        [95,77,73,76,71,B-392],rowh=21)
y=cap(y,"<b>Table 4.</b> Polynomial classifications for all 128 outputs per program arm. “Opposite” matches the other scope exactly. “Different” matches neither formula under the substitution.")
y=para(y,"All 241 correct executed answers across the three program conditions matched the intended polynomial. Under Contrast, 26 expressions implemented exactly the opposite scope, compared with five for Repeat. This is consistent with interference from the reference. The data cannot establish copying.")
y=para(y,"<b>Two traces illustrate both directions.</b> In Figure 1, Repeat subtracts 3 × 16 for the per-box sale. Contrast correctly subtracts 3 × 4. In test pair 25, second draw, three baskets hold eleven apples each. With six removed per basket, Repeat yields 3 × 11 – 6 × 3 = 15. Contrast yields 27 for both phrasings. Its program is valid but applies the adjustment just once.")
end(y)


y=page(5,"Choosing between equations")
y=head(y,"5    Does supplying the equations help?")
y=para(y,"A solver that struggles to construct an expression might still discriminate between two finished alternatives. I added this exploratory diagnostic during generation and locked it separately before inspecting the main test outputs. It reuses all 128 targets. It is a change of task, with both candidate groupings supplied and no demonstrations.")
y=sub(y,"5.1    Reverse the order before interpreting a preference")
y=para(y,"For each question, I presented equations T and E with the actual numbers and sign substituted. I then swapped A and B in a fresh request. The model was asked to choose a letter without calculating the answer. Each call reads the next-token logits for bare A and B. No answer is sampled. For a question <i>q</i>, define a margin oriented toward the per-group equation as")
box(X,y+1,B,35,soft)
label(X+22,y+12,"m(q) = ½ [(logit B – logit A) when E is B  +  (logit A – logit B) when E is A].",11.4,ital)
label(R-12,y+13,"(2)",10,base,dim,"right")
y+=46
y=para(y,"A positive margin selects E and a negative one selects T. A tie fails. A constant preference for one letter cancels in this average, although interactions with wording or position may remain. A pair is correct only if the total question has a negative margin and its per-group counterpart has a positive one.")
y+=5
ci=rows("choice_items")
x0=X+40; z=198
side=y
def scale(a):return (a+.66)/.78*z
def pt(a,b):return x0+scale(a),H-side-z+scale(b)
cx,cy=pt(0,0)
box(x0,side,cx-x0,H-cy-side,"DCEFEB")
for v in [-.6,-.4,-.2,0]:
    vx,vy=pt(v,v)
    c.setStrokeColor(rgb("445665" if v==0 else "D4DEE1")); c.setLineWidth(.75 if v==0 else .38)
    c.line(vx,H-side,vx,H-side-z);c.line(x0,vy,x0+z,vy)
    tick=f"{v:.1f}" if v else "0"
    label(vx,side+z+6,tick,8.3,sans,dim,"center")
    label(x0-5,H-vy-3,tick,8.3,sans,dim,"right")
c.setStrokeColor(rgb(gray));c.setLineWidth(.6);c.rect(x0,H-side-z,z,z,stroke=1,fill=0)
c.setDash([3,2]);c.line(*pt(-.66,-.66),*pt(.12,.12));c.setDash()
for t,e in zip(ci[::2],ci[1::2]):
    a,b=float(t["group_margin"]),float(e["group_margin"])
    x,y0=pt(a,b)
    win=a<0 and b>0
    c.setFillColor(rgb(teal if win else (rust if a>0 else "46647A")))
    c.setStrokeColor(rgb(white));c.setLineWidth(.42);c.circle(x,y0,3.8 if win else 2.65,fill=1,stroke=1)
label(x0+z/2,side+z+21,"Margin for the total question",9.1,sb,ink,"center")
c.saveState();c.translate(X+7,H-side-z/2);c.rotate(90);c.setFillColor(rgb(ink));c.setFont(sb,9.1);c.drawCentredString(0,0,"Margin for the per-group question");c.restoreState()
label(x0+7,side+9,"Both correct",8.3,sb,teal)
x1=X+264
label(x1,side+1,"Choice after averaging orders",10.5,sb)
u=side+22
for descriptor,num in [("Total for both questions",62),("Per group for both",1),("Both correct",1),("Both reversed",0)]:
    rule(u,x1,R-x1)
    label(x1,u+7,descriptor,9.5,sans,ink)
    label(R-2,u+7,num,9.7,sb,teal if descriptor=="Both correct" else ink,"right")
    u+=21
rule(u,x1,R-x1)
u=para(u+11,"For the mugs in Figure 1, the margin moves from –0.155 to –0.132. That is a shift in the right direction. Both values are still negative, so the averaged readout selects the total equation twice.",10.5,13,0,x1,R-x1,dim,base,False)
y=cap(side+239,"<b>Figure 3.</b> One point per pair. The shaded quadrant requires two correct decisions. Above the diagonal, the per-group wording increases preference for E. Only one point reaches the correct quadrant.")
y=sub(y,"5.2    Position dominates the readout")
y=para(y,"Option A had the higher logit in 255 of 256 presentations. Reordering changed the preferred equation on 127 of 128 questions. No question selected the correct equation in both orders. The averaged margin solved 63/64 total questions and 2/64 per-group questions. Just one pair passed.")
y=para(y,"Preference shifted toward E for 35 pairs and away for 29 (median change +0.017 logits). Option order is known to affect multiple-choice evaluation [8]. These results caution against treating a two-choice response as direct evidence of semantic understanding. Parentheses also make E longer, and a bare-letter readout ignores probability on other tokens.")
end(y)


y=page(6,"Discussion and references")
y=head(y,"6    Interpretation and limits")
y=sub(y,"6.1    Relation to prior work")
y=para(y,"PAL delegates computation to an interpreter [3]. Chain-of-thought prompting instead elicits written intermediate steps [4]. Here, both the executed result and the stated number are available for the same program response, so changing the scorer does not require another generation. Switching from a program to written reasoning also changes the prompt, the examples’ format and the amount of generated text.")
y=para(y,"Contrast sets test whether a prediction responds to a controlled change in the input [5]. SVAMP shows the value of small variations in arithmetic stories [6], and GSM-Symbolic examines performance across numerical instantiations [7]. Here, two scopes share a numerical draw. One version of the pair also serves as an unlabeled reference for the other. Contrastive chain-of-thought prompting supplies both valid and invalid reasoning demonstrations [9]. The reference here contains only a question.")
y=sub(y,"6.2    What the design leaves open")
y=para(y,"Each story belongs to one operation sign. Any difference between addition and subtraction therefore also reflects differences in story content. Several scope markers recur, and the templates share one algebraic family. Resampling stories preserves dependence between draws, but the interval cannot describe the diversity of natural mathematics problems. Familiar story patterns may have appeared in pretraining.")
y=para(y,"Only one quantized model, two demonstrations and one decoding rule were tested. Repeat versus Contrast tests one specific way of supplying a reference. Showing the target first, requiring a comparison in words, or varying demonstration order could change behavior. The probe removes equation construction while introducing option bias and unequal expression lengths. It cannot localize a deficit to a particular internal step.")
y=sub(y,"6.3    Conclusion")
y=para(y,"On these 64 pairs, an exact interpreter solved both versions most often when given just the target. A contrasting reference did not reliably improve pair accuracy over repetition. It frequently made two distinct questions yield the same number. Recording which equation was produced, alongside whether it passed, exposed a change that overall accuracy largely concealed.")
y=head(y+2,"References")
refs=[
("K. Cobbe et al. (2021).","Training Verifiers to Solve Math Word Problems.","arXiv:2110.14168.","https://arxiv.org/abs/2110.14168"),
("Qwen Team.","Qwen2.5-0.5B-Instruct-GGUF.","Model card and Q8_0 release, rev. 9217f5d.","https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67"),
("L. Gao et al. (2023).","PAL: Program-aided Language Models.","ICML, PMLR 202, 10764–10799.","https://proceedings.mlr.press/v202/gao23f.html"),
("J. Wei et al. (2022).","Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.","NeurIPS 35.","https://proceedings.neurips.cc/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html"),
("M. Gardner et al. (2020).","Evaluating Models’ Local Decision Boundaries via Contrast Sets.","Findings of EMNLP, 1307–1323.","https://aclanthology.org/2020.findings-emnlp.117/"),
("A. Patel, S. Bhattamishra and N. Goyal (2021).","Are NLP Models Really Able to Solve Simple Math Word Problems?","NAACL, 2080–2094.","https://aclanthology.org/2021.naacl-main.168/"),
("I. Mirzadeh et al. (2025).","GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models.","ICLR.","https://openreview.net/forum?id=AjXkRZIvjB"),
("P. Pezeshkpour and E. Hruschka (2024).","Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions.","Findings of NAACL.","https://aclanthology.org/2024.findings-naacl.130/"),
("Y. K. Chia et al. (2023).","Contrastive Chain-of-Thought Prompting.","arXiv:2311.09277.","https://arxiv.org/abs/2311.09277")]
for i,(auth,name,venue,address) in enumerate(refs,1):
    label(X,y+1.8,f"[{i}]",9.05,sb,dim)
    y=para(y,auth+" "+link(name,address)+" <i>"+venue+"</i>",9.55,11.65,4.4,X+19,B-19,just=False)
end(y)

y=page(7,"Appendix")
y=head(y,"A    Reproduction and prior evidence")
y=sub(y,"A.1    Earlier GSM8K study")
y=para(y,"This motivating experiment predates the paired study. It used 24 GSM8K training questions for development and 128 official test questions, after excluding prior project examples and repeated numeric templates. A seeded shuffle sampled eligible template groups (seed 20261130 with a split-specific hash). The ledger records an earlier missing prompt and a conservative topic exclusion. Scores need not match those on the complete benchmark.")
g=m["gsm"]
conditions=["answer_only","concise_cot","single_expression","multi_assignment"]
tab=[]
for k,name in zip(conditions,["Direct answer","Brief reasoning","One expression","Named assignments"]):
    u=g["test"]["views"]
    key="executor" if k in conditions[2:] else "self_report"
    d=g["dev"]["views"][k+"/"+key]["correct"]
    row=[name,f"{d}/24",u[k+"/self_report"]["correct"],u[k+"/executor"]["correct"] if k in conditions[2:] else "–",f'{u[k+"/"+key]["mean_total_tokens"]:.2f}']
    tab.append(row)
y=table(y+3,["Format","Dev","Test stated","Test executed","Tokens/item"],tab,[134,58,85,99,B-376],rowh=21)
y=cap(y,"<b>Table A1.</b> Development selects on the scored view (execution for programs). Test columns count correct responses out of 128. Token means include demonstrations and generated tokens.")
y=para(y,"Selection maximized development correct counts within each family. Total tokens broke the program tie (8,331 versus 9,775). Execution alone solved 14 test items and concise reasoning alone solved 28. The paired difference was –10.94 points (95% question bootstrap interval [–20.31, –1.56]). Of those 28 losses, 26 had an accepted but wrong expression. On the same expression generations, execution fixed 26 stated-answer failures and lost two previously correct answers.")
y=para(y,"Both studies use the same pinned GGUF checkpoint. The earlier run used a Linux source build. The new run used the Windows x64 CPU wheel of llama-cpp-python 0.3.19. Scores from different tasks and runtimes are kept separate. The 608 earlier generations were rescored from the archive.")
y=sub(y,"A.2    Request accounting and verification")
a=m["dev"];b=m["test"];u=m["probe_dev"];v=m["probe_test"]
y=table(y+2,["Experiment","Dev calls","Test calls","Dev tokens","Test tokens"],[
    ["GSM8K archive","96","512","33,268","177,368"],
    ["Scope generation",a["calls"],b["calls"],fmt(a["tokens"]),fmt(b["tokens"])],
    ["Order probe",u["calls"],v["calls"],fmt(u["input_tokens"]),fmt(v["input_tokens"])]],
    [145,68,72,91,B-376],rowh=20.5)
y=cap(y,"<b>Table A2.</b> Generation counts include input and output through the first end token or the cap. The probe counts input only. A separate clean-install replay of development added 16 generations and 8 probe calls (6,296 tokens), excluded from the benchmark. Token totals do not measure latency.")
y=para(y,f"Run {codefont('python reproduce.py')} from the repository root using Python 3.12. The offline path verifies identities, counts and raw responses, reconstructs the scores and checks the reported metrics. {codefont('python independent.py')} rebuilds the labels by repeated addition, parses saved outputs independently and checks the interval by convolution. The README also gives full regeneration commands and the exact model revision and SHA-256.")
y=para(y,"<b>Use of AI tools.</b> OpenAI Codex assisted with experiment design, implementation, execution, verification, writing and typesetting. The responses evaluated in this paper were produced by the specified Qwen checkpoint.",9.75,12.4,0,col=dim,just=False)
end(y)
c.save()
