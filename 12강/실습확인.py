"""Reproduce exact hands-on formulae and compare every published factual room/day result."""
import json
from pathlib import Path
from fractions import Fraction as F
root=Path(__file__).resolve().parent
result=json.loads((root/'훈련결과.json').read_text());ka,kb=F(1,2),F(1,2)
p=[[F(9,10),F(1,10)],[F(1,10),F(9,10)]]
seq=sum(k*a*b for k,(a,b) in zip([ka,kb],p))
tok=(ka*p[0][0]+kb*p[1][0])*(ka*p[0][1]+kb*p[1][1])
assert (seq,tok)==(F(9,100),F(1,4))
assert [f['after_record_edit'] for f in result]==[['서쪽방','화요일'],['서쪽방','월요일'],['서쪽방','화요일'],['서쪽방','화요일']]
assert all(f['parameters_unchanged'] and f['training_queries_correct']==f['queries_scored']==4 and f['training_candidates']==4 and f['inference_candidates']==2 for f in result)
assert [(f['variant'],f['training_index_layouts']) for f in result]==[('sequence',1),('token',1),('sequence',16),('token',16)]
assert result[1]['selected_records'][0]==['도서부','체육부']
assert result[1]['training_nll'][0][1]==1.48737 and result[1]['training_nll'][-1][1]==.03302 and result[3]['training_nll'][-1][1]==.04139
print('두 식',seq,tok,'· 네 쌍 모두 일치 · 문서 한 칸 바꾼 뒤 고정 배치 토큰만 요일 틀림 · 학습 체크포인트 확인')
