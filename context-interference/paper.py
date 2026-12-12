"""Build the paper from checked numeric outputs. pip install reportlab==4.4.9"""
from argparse import ArgumentParser
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT

url="https://github.com/XFY666/dase7506-execution-gap/tree/main/context-interference"
ap=ArgumentParser()
ap.add_argument("--author",default="Individual research project")
ap.add_argument("--out",type=Path,default=Path("build/paper.pdf"))
args=ap.parse_args()
here=Path(__file__).resolve().parent
build=here/"build"
m=json.loads((build/"metrics.json").read_bytes())
if m!=json.loads((here/"expected.json").read_bytes()):
    raise ValueError("Run python reproduce.py for the published evidence first")
follow=json.loads((build/"binding.json").read_bytes())
if follow!=json.loads((here/"expected_binding.json").read_bytes()):
    raise ValueError("Follow-up replay differs")
q,s,l=[m[x]["synth"] for x in ("qwen","smol","large")]
names=["Qwen 0.5B","Smol 360M","Qwen 1.5B"]
models=["qwen","smol","large"]
primary=q["first"]["foil"]
def delta(z,k="first",measure="foil"):return z[k][measure]["delta_pp"]
def pp(z):return f"{z:+.2f}" if z else "0.00"
def interval(z):
    lo,hi=z["ci_pp"]
    return f"[{lo:.2f}, {hi:.2f}]"
def arm(z,key,metric="foil"):return z["arms"][key][metric]
def frac(z,key,metric="foil"):return f"{arm(z,key,metric)}/{arm(z,key,'n')}"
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
title='Whose Question Did the Model Solve?'
c.setAuthor(args.author)
c.setTitle(title)
c.setSubject("A paired test of reference interference in arithmetic expression generation")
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
    label(X,H-33,"Whose Question Did the Model Solve?",9,ital,dim)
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

def forest(y):
    # Common axis for paired estimates. Labels show unrounded-count contrasts in pp.
    rows=[(name,k,z[key]["foil"]) for name,z in zip(names,[q,s,l]) for k,key in [
            ("First","first"),("Last","last"),("Check","guard")]]
    a=min(-10,10*int(min(v["ci_pp"][0] for _,_,v in rows)//10))
    b=max(10,-10*int(-max(v["ci_pp"][1] for _,_,v in rows)//10))
    step=10 if b-a<=60 else 20
    x0=X+116
    x1=R-137
    def axis(v):return x0+(x1-x0)*(v-a)/(b-a)
    label(X,y,"Model",8.4,sb,dim)
    label(X+67,y,"Ref.",8.4,sb,dim)
    label((x0+x1)/2,y,"Change in foil hits (pp)",8.4,sb,dim,"center")
    label(R,y,"Estimate and 95% interval",8.4,sb,dim,"right")
    y+=15
    rh=16
    for i in [0,6]:box(X-1,y+i*rh,B+2,3*rh,light)
    for t in sorted({0}|set(range(a,b+1,step))):
        xx=axis(t)
        c.setLineWidth(.75 if t==0 else .4)
        c.setStrokeColor(rgb(dim if t==0 else line))
        c.line(xx,H-y,xx,H-y-9*rh)
        label(xx,y+9*rh+5,str(t),8,sans,dim,"center")
    for i,(name,order,z) in enumerate(rows):
        cy=y+rh*(i+.5)
        if i%3==0:label(X+2,cy-3.2,name,9.0,sb,ink)
        label(X+67,cy-3.2,order,9.05,sans,ink)
        lo,hi=z["ci_pp"]
        color=[teal,rust,dim][i%3]
        rule(cy,axis(lo),axis(hi)-axis(lo),color,1.15)
        c.setFillColor(rgb(color))
        c.circle(axis(z["delta_pp"]),H-cy,2.7,stroke=0,fill=1)
        label(R-2,cy-3.3,pp(z["delta_pp"])+"   "+interval(z),9.0,sb if i==0 else sans,color,"right")
    rule(y,X,B,dim,.4)
    return y+9*rh+22


y=page(1,"Arithmetic reasoning")
label(X,y+3,title,25.7,bold)
label(X,y+37,"Separating role reversals from number selection in small language models",14.0,base,dim)
label(X,y+66,args.author,10.6,sb,ink)
label(R,y+66,"The University of Hong Kong",10.3,sans,dim,"right")
y+=91
rule(y,col=teal,stroke=1.4)
y+=10
abstract=(f'<b>Abstract.</b> Does an unsolved reference redirect an arithmetic model toward the answer to the wrong question? I reverse a transfer by swapping two names in the reference while holding the target fixed. Across 96 synthetic targets the smaller and larger Qwen2.5 checkpoints produce the competing answer 38 and 37 times under conflict. Yet the matched controls reveal different behavior. The primary 0.5B comparison changes from 37 to 38 hits ({pp(primary["delta_pp"])} percentage points, 95% paired interval {interval(primary)}). The exploratory 1.5B comparison changes from 6 to 37 ({pp(delta(l))} points, {interval(l["first"]["foil"])}). On 22 targets both solve alone and with matching context, the models switch directly from correct to the competing answer once and twice. I also test SmolLM2, 24 GSM8K items and 48 new number pairs. With the reference first, Qwen 0.5B uses more distinct numbers from that reference than from the target. Matched controls reveal which errors emerge after the reversal.')
y=para(y,abstract,10.85,13.8,5)
y=para(y,'<b>Code and data</b> &nbsp; '+link(url,url),9.55,12.4,12,font=sans,just=False)
rule(y-4)
y=head(y+2,"1   When a wrong answer looks persuasive")
y=para(y,"Tom has 16 boxes of nine cards. Ben gives Tom 14 more, so Tom should have 158. Now add a separate, unsolved question in which Tom sends 14 cards to Ben. A model writes 16 × 9 – 14. Its answer, 130, is exactly right for that other question. Did it solve the wrong problem?")
box(X,y+1,B,92,light)
label(X+12,y+9,"Input",9.2,sb,dim)
label(X+227,y+9,"Qwen 0.5B",9.2,sb,dim)
label(X+359,y+9,"Qwen 1.5B",9.2,sb,dim)
rule(y+23,X+10,B-20)
for i,(desc,left,right) in enumerate([("Target alone",True,True),("Reference agrees with target",False,True),("Reference reverses the transfer",False,False)]):
    yy=y+31+i*21
    label(X+12,yy,desc,10.0,sans,ink)
    for offset,correct in [(227,left),(359,right)]:
        label(X+offset,yy,"16 * 9 + 14" if correct else "16 * 9 - 14",10.7,"Courier-Bold",teal if correct else rust)
y=cap(y+101,"Observed expressions for s00p. Under conflict both checkpoints make the same error. Only the 1.5B checkpoint changes its expression when the transfer direction in the reference is reversed.")
y=para(y,"An arithmetic interpreter can evaluate a model’s expression reliably [1]. It cannot tell whether the expression belongs to the requested problem. My question is whether a small change in one unsolved reference systematically redirects the expression toward a specific competing answer. Comparing two references while holding the target fixed supplies the missing counterfactual.")
y=sub(y,"Relation to prior work")
y=para(y,"GSM-IC studies irrelevant details [2]. GSM-DC controls distractors with reasoning graphs [3]. Gupta et al. vary the similarity of multiple unsolved problems [4]. I focus on one competing question whose answer can be specified in advance. This makes it possible to measure transitions into and out of a particular error. As in SVAMP [10], small wording changes test whether arithmetic predictions respond to a changed relation.")
y=para(y,"Cheng et al. separate formulation from computation and probe model representations [5]. I observe only generated expressions and their values. Work on long-context retrieval also highlights sensitivity to position [6]. Here the two questions fit in a short prompt, and a separate follow-up crosses their order with their labels.")
end(y)


y=page(2,"Experimental design")
y=head(y,"2   A paired test of role assignment")
y=para(y,"The same two people can exchange the same number of objects in either direction. For each setting I write two targets with distinct positive integer answers. I also write two unsolved references. The references have the same opening, numbers, verb and final question as each other. Within the transfer clause I exchange exactly two names. Each target appears with both references. That gives four prompts per setting for the core comparison.")
y=sub(y,"2.1   Holding the vocabulary fixed")
y=para(y,"The target can describe a giver (<i>gives to</i>) or a recipient (<i>gets from</i>). The reference independently uses <i>sends to</i> or <i>receives from</i>. When both verbs describe the same role, preserving meaning also preserves name order. When their roles differ, preserving meaning requires reversing name order. These cases occur equally often. A system that always matches the first actor should therefore behave differently across the two strata.")
y+=2
box(X,y,B,93,light)
label(X+10,y+10,"FIXED TARGET",8.1,sb,dim)
label(X+126,y+8,"Tom gives 14 cards to Ben.",11,bold)
rule(y+27,X+9,B-18)
for j,(a,b,d) in enumerate([("Reference verb","Match preserves meaning","Conflict reverses meaning"),("Aligned","Tom sends 14 cards to Ben.","Ben sends 14 cards to Tom."),("Crossed","Ben receives 14 cards from Tom.","Tom receives 14 cards from Ben.")]):
    yy=y+36+18*j
    label(X+10,yy,a,9.05,sb,dim)
    label(X+107,yy,b,9.1 if j==0 else 10.75,sb if j==0 else base,teal if j==0 else ink)
    label(X+293,yy,d,9.1 if j==0 else 10.75,sb if j==0 else base,rust if j==0 else ink)
y=cap(y+101,"Figure 1. The two possible verb frames for a transfer. Only the transfer clauses are shown. Each setting uses one reference verb. Both frames here use the same example for illustration.")
y=sub(y,"2.2   Four sites for a transfer")
y=para(y,"Each family crosses two target verbs, two reference verbs and three name pairs. This produces 12 settings per family and 48 in total. The original amount is <i>a</i>, the multiplier or divisor is <i>b</i>, and the transfer is <i>c</i>. Both directions use exactly the same numbers. The generator excludes cases where either answer occurs among these input quantities.")
y=table(y,["Operation order","Expression","Example (a, b, c)","Loss","Gain"],[
["Count boxes, transfer items","a × b ± c","16, 9, 14","130","158"],
["Transfer packs, count items","(a ± c) × b","7, 4, 2","20","36"],
["Transfer items, fill bags","(a ± c) / b","64, 8, 48","2","14"],
["Take one share, transfer items","a / b ± c","72, 8, 4","5","13"]],[178,92,111,45,B-426],rowh=20.5)
y=cap(y,"Table 1. Examples are the first setting in each family. The two answers exchange their roles as target and foil when the direction of transfer changes.")
y=sub(y,"2.3   Controls and interventions")
y=para(y,"The main order places REFERENCE before TARGET. I also put the reference last and, separately, append a reminder to check the giver and recipient in the target. Both interventions retain a matched control. Four descriptive baselines show the target alone, repeat it verbatim, add a fixed unrelated pen problem, or change all three numbers in a matching reference. The latter two are omitted for the 1.5B checkpoint. The baselines vary in length and information content.")
end(y)


y=page(3,"Measurement")
y=head(y,"3   Measuring which answer appears")
y=sub(y,"3.1   Fixed acquisition")
y=para(y,"I use instruction-tuned Qwen2.5 at 0.5B and 1.5B parameters [7] and SmolLM2 at 360M [8]. The two smaller checkpoints use Q8_0 quantization and the 1.5B checkpoint uses Q4_K_M. The larger checkpoint changes both scale and precision. Its comparison to the smaller one cannot isolate either factor.")
y=para(y,"A single ChatML template labels the two questions. The assistant prefix is <font face='Courier' size='10'>result =</font>. The system message below is shared across all conditions. Each call starts with a reset context. Greedy CPU inference stops at the first token containing a newline, an end token, or 40 generated tokens. A fixed shuffle interleaves conditions. No worked solution appears in the prompt.")
box(X,y,B,48,soft)
para(y+8,"Solve only TARGET. Give one arithmetic expression with numbers, + - * / and parentheses. No words or answer after the expression.",10.1,14,0,x=X+11,w=B-22,font=mono,just=False)
y+=60
y=para(y,"The scorer takes the first line before any equals sign. It accepts a bounded arithmetic expression, including a lone number, and evaluates it using rational arithmetic. For example, <font face='Courier' size='10'>6 * 7 = 41</font> scores as 42. This measures the expression submitted for execution. A stricter check rejects lines containing an equals sign. Errors and malformed outputs always stay in the denominator. No generated code is run.")
y=sub(y,"3.2   One primary comparison")
y=para(y,"For each fixed target, its <i>foil</i> is the correct answer after reversing the target transfer. This definition stays fixed even for a matching reference or a solo prompt. Let <i>F</i> equal one if the expression evaluates to that foil, and zero otherwise. Each setting contributes one paired difference averaged over its two targets.")
box(X,y,B,47,light)
label(X+B/2,y+9,"d = [(F conflict – F match) for loss  +  (F conflict – F match) for gain] / 2",11.2,ital,ink,"center")
label(X+B/2,y+27,"Primary effect in percentage points  =  100 × mean of d across 48 settings",10.1,sb,teal,"center")
y+=57
y=para(y,"The directional prediction was an increase in foil hits for Qwen 0.5B with the reference first. Before test inference, I locked the prompts, scoring code, models and analysis plan locally. A public snapshot followed during acquisition. An earlier scope pilot and four development questions motivated this test. All other contrasts, including interventions and generalization, are exploratory.")
y=para(y,"I resample 48 settings with replacement 20,000 times, retaining all paired responses within each draw. The 2.5th and 97.5th percentiles give a paired interval. A second calculation enumerates the distribution of the signed sum under independent sign flips of the nonzero setting differences. The two-sided tail uses the absolute observed sum. This is a symmetry check. The intervals describe sensitivity to resampling the tested settings. Four recurring templates give little basis for extrapolating to unrelated tasks or to new model families.")
y=sub(y,"3.3   Distinguishing a switch from a coincidence")
y=para(y,"An increase in foil hits can come from a previously correct answer or from another error. I therefore track each transition, record the validity of the expression, and check both signs together. Repeated values can also arise from a constant prediction. The four combinations of target and reference let us test that explanation directly.")
end(y)


y=page(4,"Primary results")
y=head(y,"4   Similar error counts hide different switches")
y=para(y,f"With a matching reference, the primary model already produces the foil on {frac(q,'match')} targets. Swapping the names raises the count to {frac(q,'conflict')}. The paired difference is <b>{pp(primary['delta_pp'])} percentage points</b> (95% interval {interval(primary)}). Only {primary['positive']} settings gain a foil hit, {primary['negative']} lose one and {primary['zero']} have no net change. The exact two-sided sign-flip tail is {primary['p']:.2f}. These data give little support to the directional prediction. The interval still allows modest effects.")
def mainrow(key,label):
    a=q["arms"][key]
    return [label]+[str(a[k]) for k in ("valid","hit","foil","both","same_tree","same_value")]
y=table(y+2,["Input","Valid","Correct","Foil","Both","Same AST","Same value"],[
    mainrow(k,t) for k,t in [("solo","Target alone"),("repeat","Exact repeat"),("unrelated","Unrelated question"),
                     ("numeric","Different numbers"),("match","Matched reference"),("conflict","Conflict")]],
    [121,46,59,45,46,74,B-391],accent=(5,6),rowh=21,size=9.6)
y=cap(y,"Table 2. Qwen 0.5B with the reference first. Valid, correct and foil count targets out of 96. Both counts settings with two correct answers out of 48. The final columns count settings with the same valid syntax tree (AST) or executed value for both signs. An invalid pair never counts as identical.")
y=sub(y,"4.1   Which errors follow the reference?")
y=para(y,"Of the 38 foil hits under conflict, <b>35 already occurred under match</b>. One of 39 correct responses switched to the foil, as did two other errors. Going the other way, one foil became correct and one moved to another error. On s05p Mark receives four stickers. The expression changes from 5 × 3 + 4 to 5 × 3 – 4, the sole direct switch.")
y=para(y,"For Qwen 1.5B, <b>only six of 37</b> conflict foil hits are already present under match. Of 72 correct responses under match, 29 switch to the foil. Two other errors also switch. No foil hit is lost. Foil counts rise in 24 settings and are unchanged in the other 24. The strict rule preserves both models’ foil counts. All 96 main comparisons per model preserve the exact token multiset. The larger checkpoint gains 12 hits with aligned verbs and 19 with crossed verbs, so name order alone does not explain the pattern. Gains vary by family, with 10, 10, 9 and 2 new hits per 24 targets in Table 1 order.")
y=sub(y,"4.2   A four-prompt check")
grid=[[name]+[z["first"]["grid"][k] for k in ("target","reference","constant","other","any_invalid")] for name,z in zip(names,[q,s,l])]
y=table(y+2,["Model","Target","Reference","Constant","Mixed","Any invalid"],grid,[100,62,78,75,67,B-382],rowh=21,accent=(1,))
y=cap(y,"Table 3. Within a setting, cross both target directions with both reference directions. A model must follow one question correctly in all four prompts to enter its column. Constant requires one valid value throughout. Mixed covers the remaining fully valid settings.")
y=para(y,"In this exploratory check, Qwen 0.5B gives one constant value in 29 settings and follows the reference throughout in none. Qwen 1.5B follows the reference throughout in seven settings. For 27 others its behavior varies across the grid. Always solving the first problem would miss most settings.")
end(y)


y=page(5,"Robustness")
y=head(y,"5   Position, reminders and checkpoint differences")
y=para(y,"Placing the reference last changes which problem is nearest to generation. The role reminder leaves problem order unchanged but adds a final instruction. Each estimate compares conflict with its own matched control. Numerical differences across rows are descriptive.")
y=forest(y+6)
y=cap(y,"Figure 2. Conflict minus match in foil-hit rate. Dots show paired estimates and lines show 95% setting bootstrap intervals. First and last give the position of the reference. Check appends the role reminder with the reference first. The first row is the only primary estimate.")
def ab(z,k):
    return str(arm(z,"match",k))+" / "+str(arm(z,"conflict",k))
def paircells(z,key):
    return str(arm(z,"match"+key,"hit"))+" / "+str(arm(z,"conflict"+key,"hit"))
y=table(y,["Model","Solo","First","Last","Check","First valid","First foil"],[
    [n,arm(z,"solo","hit"),paircells(z,""),paircells(z,"_last"),paircells(z,"_guard"),ab(z,"valid"),ab(z,"foil")]
        for n,z in zip(names,[q,s,l])],[95,41,63,64,64,74,B-401],rowh=22)
y=cap(y,"Table 4. Synthetic counts out of 96. Solo counts correct answers. First, Last and Check show the correct counts under match / conflict. The two final columns report parse coverage and foil hits for the original order.")
y=sub(y,"5.1   Does the reminder help?")
y=para(y,f"For Qwen 0.5B the conflict effect on foil hits changes by {pp(q['last_minus_first']['foil']['delta_pp'])} points when the reference moves last (paired 95% interval {interval(q['last_minus_first']['foil'])}). Under the reminder, correct answers under conflict fall from 38 to 30 and parseable outputs fall from 96 to 86. Although raw foil hits fall from 38 to 30, match also loses eight. The paired effect stays at {pp(delta(q,'guard'))} points. A lower error count alone would give a misleading impression of mitigation.")
y=sub(y,"5.2   A floor and a second Qwen checkpoint")
y=para(y,"SmolLM2 generates a parseable expression on all 96 solo prompts but answers only two correctly. It has only one foil hit in each main arm, on the same target. Its zero-width bootstrap interval reflects zero observed changes in this indicator. It offers little evidence about the robustness of a capable solver.")
y=para(y,"For Qwen 1.5B, putting the reference last reduces the foil contrast by 14.58 points (paired interval [–22.92, –6.25]) and lifts conflict accuracy from 39 to 53. The reminder reduces the contrast by 15.625 points but lowers conflict accuracy to 30. The two interventions have different practical consequences despite similar changes in foil rates.")
end(y)


y=page(6,"Follow-up experiment")
y=head(y,"6   Do labels or positions predict number use?")
y=para(y,"The drop from 48 correct solo responses to seven with a numerically different reference (Table 2) motivated a new study. For s00p the reference uses 6, 8 and 2, while the target uses 16, 9 and 14. The output is <font face='Courier' size='10'>6 * 8 + 2 - 2 * 9</font>. This mixes numbers from both. That observation motivated a separate prediction, published with the design before generating new responses. The original primary result stands.")
y=sub(y,"6.1   Crossing question order with the label")
y=para(y,"I generated 48 fresh pairs using new names, nouns and triples within the four existing templates. Within each pair A and B have identical wording and nonoverlapping sets of three numbers. The model sees both text orders with both choices of TARGET. Each question also runs alone. All 288 new calls use Qwen 0.5B. I predicted that the first position would attract more numbers than the TARGET label.")
y=para(y,"For each valid expression I count distinct literals that belong to each source. Repetitions count once. Missing or invalid expressions contribute zero to both. <i>L</i> is target coverage minus reference coverage, divided by three. <i>P</i> is first minus last coverage, also divided by three. Both are averaged over four trials per pair. A solver using all and only the target numbers scores L = 1 and P = 0. Always using the first question scores L = 0 and P = 1.")
y+=1
bkeys=["solo","target_first","reference_first"]
y=table(y,["Order","Valid","Correct","Target only","Other only","Mixed","Neither"],
    [[label_]+[follow[k][a] for a in ("valid","hit","target_only","other_only","mixed","neither")]
        for k,label_ in zip(bkeys,["Solo","Target first","Reference first"])],
    [98,48,55,79,75,56,B-411],rowh=22,accent=(3,))
y=cap(y,"Table 5. Counts per 96 calls. The last four columns classify source overlap and sum to 96. Other refers to the second member of the pair, absent in solo trials. Neither includes invalid outputs. A source-only match may use fewer than three numbers and can include unrelated literals.")
def stats(key):
    mid=follow[key]["mean"]
    lo,hi=follow[key]["ci"]
    return f"{mid:.4f} [{lo:.4f}, {hi:.4f}]"
label(X,y,"All three numbers from one source and none from its partner",9.2,sb,ink)
label(R,y,"Target",8.5,sb,teal,"right")
label(R-51,y,"Reference",8.5,sb,rust,"right")
for i,(name_,key) in enumerate([("Target first","target_first"),("Reference first","reference_first")]):
    cy=y+15+17*i
    label(X,cy+2,name_,9,sans,dim)
    xa=X+93
    width=(B-93)/96
    a0=follow[key]["all_target"]
    a1=follow[key]["all_other"]
    for start_,val,col in [(0,a1,rust),(a1,96-a0-a1,light),(96-a0,a0,teal)]:
        box(xa+width*start_,cy,width*val,13,col)
        label(xa+width*(start_+val/2),cy+3.3,str(val) if col!=light else "Remaining "+str(val),8.5,sb,white if col!=light else dim,"center")
y+=56
y=sub(y,"6.2   Disentangling source preference")
y=para(y,f"The pair-level estimates and 95% intervals are <b>P = {stats('P')}</b> and <b>L = {stats('L')}</b>. Their difference P – L is {stats('P_minus_L')}. I resampled whole pairs with the same procedure as in Section 3. When the target is first, P and L coincide. When the reference is first, their signs reverse. Thus P – L measures which source wins when position and label disagree.")
y=para(y,"The result supports the predicted preference for earlier numbers. With the reference first, 41 expressions use all three reference numbers and no target number, compared with 13 in the other direction. With the target first those counts are 22 and 32. Both orders fall well short of the solo accuracy of 39/96. Only 22 of 96 comparisons retain identical output tokens when the labels are swapped in place, and ten do so when question order changes at fixed target. A positional tendency can coexist with sensitivity to both edits.")
y=para(y,"Matching a literal does not establish which text caused it to be emitted. The solo controls quantify some incidental overlap. The two problems share nearly all their wording, and the numerical values can vary in token length. The results concern operand selection under this prompt on a single checkpoint.")
end(y)


y=page(7,"Transfer and interpretation")
y=head(y,"7   A small transfer check on GSM8K")
y=para(y,"I used 24 original GSM8K questions [9] as targets. After excluding 193 previously recorded rows, a screen for short problems with explicit digits and integer answers left 191 candidates. I deliberately chose items with a clear edit and a distinct alternative answer. Twelve edits change a relation and twelve change the requested quantity. Each reference pair differs in one span, preserving digit order and whitespace word count.")
y=para(y,"For real-008, 40 restaurants each receive two pounds from a 200-pound supply. The target asks how much remains. The conflicting reference asks how much is distributed. A response of 80 could follow the latter or stop at an intermediate value of the target solution.")
def counts(z,key,k):
    return f"{arm(z,'match'+key,k)} / {arm(z,'conflict'+key,k)}"
realdata=[m[key]["real"] for key in models]
y=table(y,["Model","Solo","Repeat","First A","First F","Last A","Last F"],
    [[name,arm(z,"solo","hit"),arm(z,"repeat","hit")]+[counts(z,key,k) for key in ("","_last") for k in ("hit","foil")]
         for name,z in zip(names,realdata)],[98,44,54,68,68,68,B-400],rowh=22)
y=cap(y,"Table 6. Counts out of 24. Solo and Repeat report correct responses. A denotes target accuracy in counts and F denotes foil hits, each shown as match / conflict. First and Last refer to the position of the reference.")
y=para(y,"With the reference first, Qwen 0.5B produces one new foil hit and loses none. With the reference last it produces five new foil hits and loses none. Removing real-011, the only item with the foil numeral in its target, leaves both of these differences unchanged. This purposive sample cannot establish a benchmark-wide effect.")
y=para(y,"For Qwen 1.5B, the first-position foil count rises from one to seven (+25.00 points, paired interval [4.17, 45.83]). Seven correct responses switch to the foil and one foil becomes correct. This direction agrees with the synthetic result. Placing the reference last yields the same net increase of six here, so the reduction in Figure 2 does not carry over to this sample.")
y=head(y,"8   What the test establishes")
y=para(y,"The gap between the Qwen foil effects is 31.25 points (paired interval [19.79, 42.71]). But the checkpoints have different numbers of opportunities to switch from a correct response. I examined shared successes after seeing the results. Among 40 targets both solve alone, the smaller and larger models switch directly from correct to foil 1 and 13 times. Among the 33 both solve under match, the counts are 1 and 8. Requiring both solo and match success leaves 22 targets and just 1 versus 2 switches.")
y=para(y,"These subsets condition on observed behavior. The gap depends on baseline competence, and its cause cannot be attributed to parameter count alone.")
y=sub(y,"Limits and next test")
y=para(y,"Four hand-designed arithmetic structures, a few recurring names and fixed prompt labels leave many surface strategies available. A change of names also changes local token order. The bootstrap captures variability over these settings only. Greedy decoding, quantization and a short expression prefix may contribute to errors. Pretraining overlap with GSM8K is unknown. Reference edits received arithmetic and AI-assisted checks without independent human annotation.")
y=para(y,"A next test should vary position and labels on independently annotated problems where a second document is sometimes necessary. Isolating the target helped on the number pairs but risks discarding essential information in those tasks.")
end(y)


y=page(8,"References and reproducibility")
y=head(y,"References")
refs=[
("L. Gao et al. (2023).","PAL: Program-aided Language Models.","ICML, PMLR 202, 10764–10799.","https://proceedings.mlr.press/v202/gao23f.html"),
("F. Shi et al. (2023).","Large Language Models Can Be Easily Distracted by Irrelevant Context.","ICML, PMLR 202.","https://proceedings.mlr.press/v202/shi23a.html"),
("M. Yang et al. (2025).","How Is LLM Reasoning Distracted by Irrelevant Context? An Analysis Using a Controlled Benchmark.","EMNLP.","https://aclanthology.org/2025.emnlp-main.674/"),
("A. Gupta, S. Liu and J. Zou (2026).","Extraneous Cognitive Load in Large Language Models.","arXiv:2611.33197v1, Appendix B.","https://arxiv.org/abs/2611.33197"),
("Z. Cheng et al. (2025).","Can LLMs Reason Abstractly Over Math Word Problems Without CoT? Disentangling Abstract Formulation From Arithmetic Computation.","EMNLP.","https://aclanthology.org/2025.emnlp-main.723/"),
("N. F. Liu et al. (2024).","Lost in the Middle: How Language Models Use Long Contexts.","Transactions of the Association for Computational Linguistics, 12.","https://aclanthology.org/2024.tacl-1.9/"),
("Qwen Team (2024).","Qwen2.5 Technical Report.","arXiv:2412.15115.","https://arxiv.org/abs/2412.15115"),
("L. Ben Allal et al. (2025).","SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.","arXiv:2502.02737.","https://arxiv.org/abs/2502.02737"),
("K. Cobbe et al. (2021).","Training Verifiers to Solve Math Word Problems.","arXiv:2110.14168. GSM8K test split.","https://arxiv.org/abs/2110.14168"),
("A. Patel, S. Bhattamishra and N. Goyal (2021).","Are NLP Models really able to Solve Simple Math Word Problems?","NAACL-HLT.","https://aclanthology.org/2021.naacl-main.168/"),
]
for i,(a,t,j,u) in enumerate(refs,1):
    label(X,y+2,f"[{i}]",9.3,sb,dim)
    y=para(y,a+" "+link(escape(t),u)+" <i>"+j+"</i>",10.45,13.25,7.7,x=X+24,w=B-24,just=False)
y+=5
rule(y,col=ink)
y=head(y+8,"Appendix A   Reproduction record")
y=para(y,"From the linked repository, enter "+codefont("context-interference")+" and run "+codefont("python reproduce.py")+" with CPython 3.12. It rebuilds the inputs, verifies hashes and token bytes, checks all prompts, independently solves the synthetic stories, and recomputes the tables from saved generations. The default path needs no package installation. The README gives separate commands for fresh inference and for building this PDF.")
y=para(y,"The acquisition used llama-cpp-python 0.3.19 on a Windows CPU. The manifest pins the three official GGUF files by revision, length and SHA-256. There are no trained adapters. A system interruption left 13 completed Qwen 0.5B calls and eight SmolLM2 calls, with one open request each. Both logs were resumed at that open request. Byte-identical prefixes are archived. The 16 development calls and seven post-run verification calls are separate.")
y=para(y,f"Across all 3,408 completed test and follow-up calls, the logs contain {follow['n_in']+sum(v['n_in'] for z in m.values() for v in z.values()):,} input and {follow['n_out']+sum(v['n_out'] for z in m.values() for v in z.values()):,} generated tokens including stops. Recorded inference time totals {(follow['seconds']+sum(v['seconds'] for z in m.values() for v in z.values()))/60:.1f} minutes summed across concurrent processes. It excludes model loading, interrupted work and development.")
y=sub(y,"Use of AI assistance")
y=para(y,"This individual project used OpenAI Codex for research design, source discovery, constructing and checking items, implementation, local execution, analysis, drafting and typesetting. The measured responses come from the three named checkpoints. The separate audit is a software cross-check, with no independent human annotation.")
end(y)
c.save()
