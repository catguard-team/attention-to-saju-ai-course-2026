"""Read the first variation of the organizer's SGFs and retain only public match facts."""
import hashlib,json,re,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
def main_sequence(raw):
    source=raw.decode('utf-8-sig',errors='replace');i=0
    def skip():
        nonlocal i
        while i<len(source) and source[i].isspace():i+=1
    def take(kind):
        nonlocal i
        skip();assert source[i]==kind,(source[i:i+50],kind);i+=1
    def node():
        nonlocal i
        take(';');props={};skip()
        while i<len(source) and source[i].isupper():
            start=i
            while i<len(source) and source[i].isupper():i+=1
            name=source[start:i];values=[];skip()
            while i<len(source) and source[i]=='[':
                i+=1;out=''
                while i<len(source) and source[i]!=']':
                    if source[i]=='\\':i+=1
                    out+=source[i];i+=1
                take(']');values.append(out);skip()
            props[name]=values
        return props
    def tree():
        nonlocal i
        take('(');items=[];skip()
        while i<len(source) and source[i]==';':
            items.append(node());skip()
        first=True
        while i<len(source) and source[i]=='(':
            child=tree()
            if first:items.extend(child)
            first=False;skip()
        take(')');return items
    return tree()
COL='ABCDEFGHJKLMNOPQRST'
def score(data):
    board={}
    def around(x,y):return [(a,b) for a,b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if 0<=a<19 and 0<=b<19]
    def connected(cell):
        group={cell};liberties=set();queue=[cell]
        while queue:
            pos=queue.pop()
            for nb in around(*pos):
                side=board.get(nb)
                if not side:liberties.add(nb)
                elif side==board[cell] and nb not in group:group.add(nb);queue.append(nb)
        return group,liberties
    moves=[]
    for item in data:
        side='B' if 'B' in item else 'W' if 'W' in item else ''
        if not side:continue
        coord=item[side][0]
        if not coord:continue
        cell=tuple(ord(c)-97 for c in coord);assert cell not in board
        board[cell]=side
        for nb in around(*cell):
            if nb in board and board[nb]!=side:
                group,lib=connected(nb)
                if not lib:
                    for stone in group:del board[stone]
        assert connected(cell)[1]
        moves.append(dict(n=len(moves)+1,side=side,xy=list(cell),coord=COL[cell[0]]+str(19-cell[1])))
    return moves
out={}
for k,spot,at,total in [(2,37,'P10',211),(4,78,'L11',180)]:
    url=f'https://deepmind-media.storage.googleapis.com/alphago/sgf-files/english/ls-vs-ag{k}/LS%20vs%20AG%20-%20G{k}%20-%20English.sgf'
    raw=subprocess.check_output(['/usr/bin/curl','-fsSL','--max-time','35',url])
    seq=main_sequence(raw);moves=score(seq);meta=seq[0]
    assert moves[spot-1]['coord']==at,(k,moves[spot-1]);assert len(moves)==total,(k,len(moves))
    out[str(k)]={'source':url,'source_sha256':hashlib.sha256(raw).hexdigest(),'turn':spot,'coordinate':at,'total_moves':len(moves),'date':meta.get('DT'),'result':meta.get('RE'),'black':meta.get('PB'),'white':meta.get('PW'),'moves':moves[:(41 if k==2 else 92)]}
(root/'서울대국.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print([(v['date'],v['black'],v['white'],v['turn'],v['coordinate'],v['result']) for v in out.values()])
