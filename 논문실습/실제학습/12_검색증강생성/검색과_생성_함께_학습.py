"""Small, trainable RAG-Sequence and RAG-Token with text-to-ID records and fixed document keys."""
import argparse
from itertools import product
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

CLUBS=('도서부','과학부','방송부','체육부')
ROOMS=('북쪽방','동쪽방','남쪽방','서쪽방')
DAYS=('월요일','화요일','수요일','목요일')
WORDS=ROOMS+DAYS
DOCS=tuple((club,ROOMS[i],DAYS[(i+1)%4]) for i,club in enumerate(CLUBS))
def info():
    return [f'{dept} 모임은 {room}, {day}입니다.' for dept,room,day in DOCS]

class RecordRAG(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Embedding(4,4)
        with torch.no_grad(): self.query.weight.copy_(torch.eye(4))
        # Keys in the retrieval index are frozen; only query-side embeddings move.
        self.register_buffer('keys',torch.eye(4))
        self.register_buffer('slots',torch.tensor([[WORDS.index(a),WORDS.index(b)] for _,a,b in DOCS]))
        self.vocab=nn.Embedding(len(WORDS)+1,12)
        self.copy_logit=nn.Parameter(torch.tensor(2.0))
        self.decode=nn.Sequential(nn.Linear(24,32),nn.Tanh(),nn.Linear(32,len(WORDS)))

    def retrieve(self,queries,k):
        scores=self.query(queries) @ self.keys.T
        ranked,ids=scores.topk(k,dim=-1)
        return ranked.log_softmax(-1),ids

    def distribution(self,ids,prev,step):
        # A compact two-slot conditional generator. At each step it reads the retrieved
        # record and the previously generated token. Output is a distribution on words.
        data=self.vocab(self.slots[ids,step])
        last=self.vocab(prev)[:,None,:].expand(-1,ids.shape[1],-1)
        generated=self.decode(torch.cat([data,last],dim=-1)).softmax(-1)
        copied=F.one_hot(self.slots[ids,step],len(WORDS)).type_as(generated)
        gate=self.copy_logit.sigmoid()
        return (gate*copied+(1-gate)*generated).clamp_min(1e-20).log()

    def likelihood(self,q,target,k,mode):
        lp_doc,ids=self.retrieve(q,k)
        prev=torch.full_like(q,len(WORDS));log_tokens=[]
        for j in range(2):
            logp=self.distribution(ids,prev,j)
            labels=target[:,None,j,None].expand(-1,k,1)
            log_tokens.append(logp.gather(-1,labels).squeeze(-1))
            prev=target[:,j]
        terms=torch.stack(log_tokens,dim=-1)
        if mode=='sequence':
            return torch.logsumexp(lp_doc+terms.sum(-1),dim=1)
        return torch.logsumexp(lp_doc[:,:,None]+terms,dim=1).sum(-1)

    @torch.no_grad()
    def best_answer(self,q,k,mode):
        # Each allowed output is an ordered room/day pair. Enumerating all 16 gives
        # exact decoding on this small candidate set, also for the sequence mixture.
        pairs=torch.tensor(list(product(range(4),range(4,8))))
        scores=torch.stack([self.likelihood(q,p[None,:].expand(len(q),2),k,mode) for p in pairs],dim=-1)
        return pairs[scores.argmax(-1)]

def run(mode,rotate):
    torch.manual_seed(77);torch.set_num_threads(1)
    q=torch.arange(4);model=RecordRAG();gold=model.slots.clone()
    # Teach the generator to copy the text of an isolated record, independently
    # of any club, question or document key. Train on every previous-token
    # context so the day does not get memorised as a function of the room.
    base_optimizer=torch.optim.Adam(list(model.vocab.parameters())+list(model.decode.parameters()),lr=.025)
    slot,prior=torch.cartesian_prod(torch.arange(len(WORDS)),torch.arange(len(WORDS)+1)).T
    for _ in range(80):
        logits=model.decode(torch.cat((model.vocab(slot),model.vocab(prior)),dim=-1))
        pretrain_loss=F.cross_entropy(logits,slot)
        base_optimizer.zero_grad();pretrain_loss.backward();base_optimizer.step()
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    curve=[]
    for n in range(201):
        # Keep all four candidates during learning so that each can receive gradients.
        if rotate:
            # Reassign rooms and days independently, keeping named clubs and keys.
            # This prevents the training labels from always pairing a room with one day.
            with torch.no_grad():
                model.slots[:,0]=gold[(q+n%4)%4,0]
                model.slots[:,1]=gold[(q+(n//4)%4)%4,1]
        nll=-model.likelihood(q,model.slots.clone(),4,mode).mean()
        if n in [0,50,100,200]:curve.append((n,round(float(nll.detach()),5)))
        if n==200:break
        opt.zero_grad();nll.backward();opt.step()
    with torch.no_grad():model.slots.copy_(gold)
    model.eval()
    _,ids=model.retrieve(q,2)
    baseline=model.best_answer(q,2,mode)
    assert torch.equal(baseline,gold)
    # Correct a record without updating model parameters, query embeddings, or the other records.
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    original_keys=model.keys.clone()
    with torch.no_grad():model.slots[0,0]=WORDS.index('서쪽방')
    repaired=model.best_answer(q,2,mode)
    assert torch.equal(original_keys,model.keys)
    assert all(torch.equal(before[n],p) for n,p in model.named_parameters())
    expected=gold.clone()
    expected[0,0]=WORDS.index('서쪽방')
    if rotate: assert torch.equal(repaired,expected), (repaired.tolist(),expected.tolist())
    assert torch.equal(repaired[1:],baseline[1:])
    def decoded(pair):return [WORDS[int(x)] for x in pair]
    return dict(variant=mode,training_index_layouts=16 if rotate else 1,edit_all_fields_match=bool(torch.equal(repaired,expected)),initial_query_encoding='질문 속 동아리명과 문서 속 동아리명에 같은 단위 벡터 부여',copy_pretraining_steps=80,training_candidates=4,inference_candidates=2,records=info(),training_nll=curve,
                selected_records=[[CLUBS[int(idx)] for idx in row] for row in ids],
                training_queries_correct=int((baseline==gold).all(-1).sum()),queries_scored=len(q),
                original=decoded(baseline[0]),after_record_edit=decoded(repaired[0]),parameters_unchanged=True,
                copy_gate=round(float(model.copy_logit.sigmoid().detach()),6),token_generator='학습한 복사 게이트와 어휘 분포의 혼합',experiment='교내 가상 기록 4개를 이용한 훈련 및 기록 교체 실험')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path);args=parser.parse_args()
    result=json.dumps([run(mode,rotate) for rotate in (False,True) for mode in ('sequence','token')],ensure_ascii=False,indent=2)
    if args.out:args.out.write_text(result+'\n',encoding='utf-8')
    print(result)
