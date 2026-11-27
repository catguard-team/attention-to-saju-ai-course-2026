"""Trace a small, local calculator tool through proposing, filtering, learning and evaluation."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import log
from pathlib import Path

END='끝'
TAIL=('점입니다','라고','기록','했다',END)
WORDS=[str(k) for k in range(2,21)]+['도서부',*TAIL]
def examples():
    for a,b in product(range(1,10),repeat=2):
        kind='합계';yield (kind,a,b),[str(a+b),*TAIL[:-1]]
        kind='담당';yield (kind,a,b),['도서부',*TAIL[:-1]]

def calculator(name,a,b):
    if name=='더하기':return str(a+b)
    if name=='큰수':return str(max(a,b))
    raise ValueError('수업용 두 연산만 실행할 수 있습니다.')

class TinyLM:
    """Conditional counts with additive smoothing; result tags allow the model to learn copying."""
    def __init__(self):
        self.counts=defaultdict(Counter)
    def context(self,kind,prefix,call,answer):
        if prefix:return ('앞 조각',prefix[-1])
        if answer is not None:return ('결과가 보인 자리',answer)
        if call is not None:return ('호출만 보인 자리',kind)
        return ('질문의 종류',kind)
    def learn(self,kind,tokens,call=None,answer=None):
        for i,w in enumerate(tokens):
            self.counts[self.context(kind,tokens[:i],call,answer)][w]+=1
    def prob(self,kind,tokens,i,call=None,answer=None):
        c=self.counts[self.context(kind,tokens[:i],call,answer)]
        return (c[tokens[i]]+.5)/(sum(c.values())+.5*len(WORDS))
    def loss(self,kind,tokens,call=None,answer=None):
        # The next 5 token weights decrease 5,4,3,2,1, with total 15.
        return sum(-(5-i)/15*log(self.prob(kind,tokens,i,call,answer)) for i in range(5))
    def first(self,kind,call=None,answer=None):
        c=self.counts[self.context(kind,[],call,answer)]
        return max(WORDS,key=lambda w:c[w])

def train_base():
    lm=TinyLM()
    for (kind,a,b),tokens in examples():
        lm.learn(kind,tokens)
        lm.learn(kind,tokens,'더하기')
    # Toy pretraining records teach the local scorer how to read a returned numeric answer.
    # They contain isolated numeric echoes, not any test sum or held-out question wording.
    for _ in range(24):
        for n in range(2,21):
            lm.learn('수 읽기',[str(n),*TAIL[:-1]],'읽기',str(n))
    return lm

def filter_record(lm,context,tokens,op,threshold=.3):
    kind,a,b=context;result=calculator(op,a,b)
    bare=lm.loss(kind,tokens)
    empty=lm.loss(kind,tokens,op)
    with_result=lm.loss(kind,tokens,op,result)
    gain=min(bare,empty)-with_result
    return {'operation':op,'arguments':[a,b],'result':result,'no_call':bare,'call_only':empty,
            'with_result':with_result,'gain':gain,'keep':gain>=threshold}

def run():
    lm=train_base();candidates=('더하기','큰수')
    # The demonstration vocabulary defines candidate tools; the learner must choose among them.
    actions=defaultdict(Counter);summary=defaultdict(Counter);traces=[]
    for (kind,a,b),tokens in examples():
        records=[filter_record(lm,(kind,a,b),tokens,op) for op in candidates]
        accepted=[r for r in records if r['keep']]
        action=max(accepted,key=lambda r:r['gain'])['operation'] if accepted else '호출 없음'
        actions[kind][action]+=1
        for r in records:summary[kind][(r['operation'],r['keep'])]+=1
        if a==3 and b==4:traces.append({'prompt':[kind,a,b],'gold':tokens,'candidates':records,'action':action})
    # New operand pairs include 10, which never occurred in the proposal/filter set.
    held=[((kind,10,n),str(10+n) if kind=='합계' else '도서부') for kind in ('합계','담당') for n in range(1,10)]
    answers=[]
    for (kind,a,b),gold in held:
        before=lm.first(kind);act=actions[kind].most_common(1)[0][0]
        after=before if act=='호출 없음' else lm.first(kind,act,calculator(act,a,b))
        answers.append({'question':[kind,a,b],'gold':gold,'before':before,'action':act,'after':after})
    assert actions['합계'].most_common(1)[0][0]=='더하기'
    assert actions['담당'].most_common(1)[0][0]=='호출 없음'
    assert all(a['after']==a['gold'] for a in answers)
    return {'candidate_generation':'허용 연산 2종을 정답 직전 위치에 제안','threshold_nats':.3,'traces':traces,
            'training_question_count':162,'action_counts':dict(actions),'test_answers':answers,
            'test_correct_before':sum(a['before']==a['gold'] for a in answers),
            'test_correct_after':sum(a['after']==a['gold'] for a in answers),'test_total':len(answers)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);args=p.parse_args()
    result=json.dumps(run(),ensure_ascii=False,indent=2)
    if args.out:args.out.write_text(result+'\n',encoding='utf-8')
    print(result)
