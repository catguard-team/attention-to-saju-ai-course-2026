"""A small 2017-style encoder/decoder. Train on toy cards and check unseen sequences."""
import argparse
import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

BOS, EOS = 0, 1
CARDS = (2, 3, 4, 5)
VOCAB = 6

class MultiHead(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads, self.key_width = heads, width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.merge = nn.Linear(width, width, bias=False)

    def split(self, value):
        batch, length, _ = value.shape
        return value.reshape(batch, length, self.heads, self.key_width).transpose(1, 2)

    def forward(self, question, memory, causal=False):
        q = self.split(self.q(question))
        k = self.split(self.k(memory))
        v = self.split(self.v(memory))
        score = (q @ k.transpose(-1, -2)) / math.sqrt(self.key_width)
        if causal:
            # A decoder query at index t may read only positions 0 through t.
            future = torch.ones(score.shape[-2:], dtype=torch.bool, device=score.device).triu(1)
            score = score.masked_fill(future, float('-inf'))
        weights = score.softmax(dim=-1)
        mixed = weights @ v
        merged = mixed.transpose(1, 2).reshape(question.shape[0], question.shape[1], -1)
        return self.merge(merged), weights

class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = MultiHead(width, heads)
        self.feed = nn.Sequential(nn.Linear(width, 2*width), nn.ReLU(), nn.Linear(2*width, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, source):
        seen, weights = self.attention(source, source)
        x = self.norm1(source + seen)
        return self.norm2(x + self.feed(x)), weights

class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.look_back, self.look_source = MultiHead(width, heads), MultiHead(width, heads)
        self.feed = nn.Sequential(nn.Linear(width, 2*width), nn.ReLU(), nn.Linear(2*width, width))
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))

    def forward(self, target, memory):
        past, past_weights = self.look_back(target, target, causal=True)
        x = self.norm1(target + past)
        seen, cross_weights = self.look_source(x, memory)
        x = self.norm2(x + seen)
        return self.norm3(x + self.feed(x)), past_weights, cross_weights

class CardTranslator(nn.Module):
    def __init__(self, width=32, heads=4, max_length=8):
        super().__init__()
        assert width % 2 == 0
        self.width = width
        self.embed = nn.Embedding(VOCAB, width)
        position = torch.arange(max_length).reshape(-1, 1)
        scale = torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
        table = torch.zeros(max_length, width)
        table[:, 0::2], table[:, 1::2] = (position*scale).sin(), (position*scale).cos()
        self.register_buffer('position', table)
        self.encoder, self.decoder = EncoderBlock(width, heads), DecoderBlock(width, heads)

    def represent(self, tokens):
        return self.embed(tokens) * math.sqrt(self.width) + self.position[:tokens.shape[1]]

    def forward(self, source, target_prefix):
        memory, enc_weights = self.encoder(self.represent(source))
        decoded, past_weights, cross_weights = self.decoder(self.represent(target_prefix), memory)
        # Tie input embeddings to pre-softmax output weights.
        logits = F.linear(decoded, self.embed.weight)
        return logits, (enc_weights, past_weights, cross_weights)

    @torch.no_grad()
    def translate(self, source):
        prefix = torch.full((source.shape[0], 1), BOS, dtype=torch.long)
        # Our synthetic task always contains three cards and a single terminal token.
        finished = torch.zeros(len(source), dtype=torch.bool)
        output = []
        for _ in range(source.shape[1] + 1):
            logits, _ = self(source, prefix)
            prediction = logits[:, -1].argmax(dim=-1)
            # -1 marks a missing position for scoring. Never feed that sentinel to the network.
            output.append(torch.where(finished, -1, prediction))
            prefix = torch.cat([prefix, torch.where(finished, EOS, prediction)[:, None]], dim=1)
            finished |= prediction == EOS
            if finished.all():
                break
        while len(output) < source.shape[1] + 1:
            output.append(torch.full_like(finished, -1, dtype=torch.long))
        return torch.stack(output, dim=1)

def task():
    # A second alphabet gives the next card, wrapping the last card back to the first.
    source = torch.tensor(list(itertools.product(CARDS, repeat=3)), dtype=torch.long)
    translation = 2 + ((source-2+1) % len(CARDS))
    gold = torch.cat([translation, torch.full((len(source), 1), EOS)], dim=1)
    order = torch.randperm(len(source), generator=torch.Generator().manual_seed(301))
    return source, gold, order[:52], order[52:]

def run(steps):
    torch.set_num_threads(1)
    torch.manual_seed(23)
    source, gold, training, test = task()
    model = CardTranslator()
    opt = torch.optim.Adam(model.parameters(), lr=.004, betas=(.9,.98), eps=1e-9)
    stats = []
    for n in range(steps+1):
        # Training gets BOS and all previous correct tokens, never the target at this position.
        desired = gold[training]
        prefix = torch.cat([torch.full((len(training),1), BOS), desired[:, :-1]], dim=1)
        logits, _ = model(source[training], prefix)
        loss = F.cross_entropy(logits.reshape(-1,VOCAB), desired.reshape(-1))
        if n % 100 == 0 or n == steps:
            stats.append({'step':n, 'training_token_nll':round(loss.item(),6)})
        if n == steps:break
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        inputs = source[test]
        guess = model.translate(inputs)
        standard = gold[test]
        prefix = torch.tensor([[BOS,2,3,4],[BOS,2,5,5]])
        logits, weights = model(inputs[:1].repeat(2,1), prefix)
        assert torch.allclose(logits[0,:2],logits[1,:2],atol=1e-5)
        assert torch.count_nonzero(weights[1].triu(diagonal=1)).item() == 0
        assert all(torch.allclose(w.sum(-1),torch.ones_like(w.sum(-1)),atol=1e-5) for w in weights)
        assert stats[-1]['training_token_nll'] < stats[0]['training_token_nll']
    return {
        'training_sequences':len(training), 'held_out_sequences':len(test), 'tokens_including_end':int(standard.numel()),
        'correct_tokens':int((standard==guess).sum()), 'exact_sequences':int((standard==guess).all(dim=1).sum()),
        'rows':stats,'same_prefix_same_logits':True,'future_attention_mass':0.0,
        'first_held_out':{'source':inputs[0].tolist(),'target':standard[0].tolist(),'greedy':guess[0].tolist()},
        'each_held_out':[{'source':src.tolist(),'target':ref.tolist(),'greedy':got.tolist(),'exact':bool(torch.equal(ref,got))} for src,ref,got in zip(inputs,standard,guess)],
        'software':torch.__version__, 'model_parameters':sum(p.numel() for p in model.parameters()),
        'architecture':{'width':32,'heads':4,'encoder_blocks':1,'decoder_blocks':1,'batch_sequences':52,'device':'CPU'},
    }

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=900)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.steps<=0:parser.error('steps must be positive')
    result=json.dumps(run(args.steps),ensure_ascii=False,indent=2)
    if args.out:args.out.write_text(result+'\n',encoding='utf-8')
    print(result)
