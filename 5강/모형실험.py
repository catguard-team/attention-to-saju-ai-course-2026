"""독립 제작한 방송 원고를 실제 학습시키는 재현 가능한 수업 예."""
from collections import Counter
from itertools import product
import json, math, random
from pathlib import Path

TRAIN=((1,3,0),(3,0,1),(1,2,1),(0,2,0),(2,1,1),(0,1,0))
TEST=((0,3,0),(3,1,1),(1,1,1),(2,3,0))
def score(w,row):
    return w[0]+w[1]*row[0]+w[2]*row[1]
def sigmoid(z):
    return 1/(1+math.exp(-z))
def logistic(rows,epochs=150):
    w=[0.,0.,0.]
    for _ in range(epochs):
        grad=[0.,0.,0.]
        for x0,x1,y in rows:
            delta=sigmoid(score(w,(x0,x1)))-y
            for j,value in enumerate((1,x0,x1)):grad[j]+=delta*value/len(rows)
        for j in range(3):w[j]-=.2*grad[j]
    return w
def gini(rows):
    p=sum(row[2] for row in rows)/len(rows)
    return 1-p*p-(1-p)*(1-p)
def tree(rows,depth=2,rng=None):
    if not depth or gini(rows)==0:
        return {'p':sum(r[2] for r in rows)/len(rows),'size':len(rows)}
    features=[0,1] if rng is None else [rng.randrange(2)]
    options=[]
    for axis in features:
        values=sorted({r[axis] for r in rows})
        for a,b in zip(values,values[1:]):
            cut=(a+b)/2
            left=[r for r in rows if r[axis]<=cut]
            right=[r for r in rows if r[axis]>cut]
            cost=(len(left)*gini(left)+len(right)*gini(right))/len(rows)
            options.append((cost,axis,cut,left,right))
    if not options:
        return {'p':sum(r[2] for r in rows)/len(rows),'size':len(rows)}
    cost,axis,cut,left,right=min(options,key=lambda x:(x[0],x[1],x[2]))
    return {'axis':axis,'cut':cut,'cost':cost,'left':tree(left,depth-1,rng),'right':tree(right,depth-1,rng)}
def leaf(node,row):
    while 'p' not in node:node=node['left' if row[node['axis']]<=node['cut'] else 'right']
    return node['p']
def make_forest(rows,count=7):
    rng=random.Random(19);trees=[]
    for _ in range(count):
        draws=[rng.randrange(len(rows)) for _ in rows]
        trees.append({'draws':[i+1 for i in draws],'model':tree([rows[i] for i in draws],2,rng)})
    return trees
def svm_grid(rows,c=1):
    # Finite candidate optimization is declared in the lecture and recorded.
    vals=[q/4 for q in range(-8,9)]
    vals_b=[q/4 for q in range(-12,13)]
    def cost(w):
        return (w[1]**2+w[2]**2)/2+c*sum(max(0,1-(2*r[2]-1)*score(w,r)) for r in rows)
    result=min(((cost((b,u,v)),b,u,v) for b,u,v in product(vals_b,vals,vals)),key=lambda q:q)
    return list(result[1:]),result[0]
def experiments():
    logw=logistic(TRAIN);svmw,svmcost=svm_grid(TRAIN)
    tr=tree(TRAIN);forest=make_forest(TRAIN)
    details=[]
    for row in TEST:
        probs=[leaf(node['model'],row) for node in forest]
        ps=[sigmoid(score(logw,row)),score(svmw,row),leaf(tr,row),sum(probs)/len(probs)]
        preds=[int(ps[0]>=.5),int(ps[1]>=0),int(ps[2]>=.5),int(ps[3]>=.5)]
        details.append(dict(row=row,outputs=ps,names=preds,leaf_probabilities=probs))
    accuracy=[sum(d['names'][j]==d['row'][2] for d in details) for j in range(4)]
    return dict(train=TRAIN,test=TEST,logistic={'batch_steps':150,'step':.2,'w':logw},svm={'C':1,'step':.25,'w':svmw,'objective':svmcost},tree=tr,forest=forest,tests=details,correct_out_of_four=accuracy)
if __name__=='__main__':
    out=experiments();print(json.dumps(out,ensure_ascii=False,indent=2))
