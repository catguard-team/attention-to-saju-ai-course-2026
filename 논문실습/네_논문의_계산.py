"""11–14강 수업 모형. Python 표준 라이브러리만 사용한다."""
from math import exp, fsum, isclose, log, prod, sqrt
import json


def softmax(scores):
    peak = max(scores)
    positive = [exp(score - peak) for score in scores]
    return [value / fsum(positive) for value in positive]


def dot(left, right):
    return fsum(a * b for a, b in zip(left, right, strict=True))


def attention():
    # 질문 하나와 단서 세 개. 각 단서는 수 두 개로 표시한다.
    query = [1, 0]
    keys = [[2, 0], [0, 1], [0, 2]]
    values = [[4, 0], [0, 2], [0, 4]]
    scores = [dot(query, key) / sqrt(len(query)) for key in keys]
    weights = softmax(scores)
    output = [dot(weights, column) for column in zip(*values)]
    assert isclose(sum(weights), 1)
    assert weights[0] > weights[1] == weights[2]
    assert all(isclose(v, expected) for v, expected in zip(output, [4 * weights[0], 6 * weights[1]]))
    return {'단서 점수': scores, '반영할 몫': weights, '섞은 값': output}


def rag():
    # 두 문서의 검색 점수가 같다는 가정이다. 아래 확률은 학습자가 손으로 푸는 예시다.
    retrieved = softmax([0, 0])
    # 문서 하나를 볼 때 정답의 첫 조각과, 그 첫 조각 뒤에서 둘째 조각을 낼 확률
    conditional = [[0.9, 0.1], [0.1, 0.9]]
    same_document = dot(retrieved, [prod(row) for row in conditional])
    each_token = [dot(retrieved, column) for column in zip(*conditional)]
    mixed_at_each_token = prod(each_token)
    assert isclose(same_document, 0.09) and isclose(mixed_at_each_token, 0.25)
    return {'검색한 두 문서의 몫': retrieved, '문서 고정 후 합산': same_document,
            '조각별로 합산한 값': each_token, '조각별 합의 곱': mixed_at_each_token}


def lora():
    # 두 입력과 두 출력을 가진 한 층, 랭크 1, alpha=1. 손계산을 위해 A의 첫 값을 고정한다.
    x, target = [1, 0], [2, 0]
    original = [[1, 0], [0, 1]]
    a, b = [1., 0.], [0., 0.]
    base = [dot(row, x) for row in original]
    def forward(a, b):
        return [out + element * dot(a, x) for out, element in zip(base, b)]
    def loss(y):
        return 0.5 * sum((estimate - wanted) ** 2 for estimate, wanted in zip(y, target))
    history = []
    for _ in range(2):
        y = forward(a, b)
        error = [v - t for v, t in zip(y, target)]
        grad_b = [e * dot(a, x) for e in error]
        grad_a = [dot(error, b) * feature for feature in x]
        # 두 기울기를 모두 이전 상태에서 구한 뒤 같은 시각에 적용한다.
        a = [v - 0.5 * g for v, g in zip(a, grad_a)]
        b = [v - 0.5 * g for v, g in zip(b, grad_b)]
        history.append({'예측 전': y, '손실 전': loss(y), 'A 다음': a, 'B 다음': b,
                        '손실 후': loss(forward(a, b))})
    merged = [[w + b[j] * a[k] for k, w in enumerate(row)] for j, row in enumerate(original)]
    assert history[1]['손실 후'] < history[0]['손실 후'] < history[0]['손실 전']
    assert all(isclose(dot(row, x), out) for row, out in zip(merged, forward(a, b)))
    return {'고정한 원래 행렬': original, '갱신 기록': history, '합친 행렬': merged}


def toolformer():
    # 툴포머의 학습 자료 선별 단계. 답의 다섯 조각에 모형 확률을 준다.
    result = 7 + 5
    weights = [5/15, 4/15, 3/15, 2/15, 1/15]
    no_call = [0.10, 0.60, 0.60, 0.50, 0.50]
    call_only = [0.20, 0.60, 0.60, 0.50, 0.50]
    with_result = [0.80, 0.60, 0.60, 0.50, 0.50]
    def loss(probabilities):
        return -dot(weights, [log(p) for p in probabilities])
    baseline = min(loss(no_call), loss(call_only))
    threshold = 0.2
    results = []
    for name, probabilities in [('계산 결과가 첫 조각에 도움', with_result), ('도움이 없는 결과', call_only)]:
        improvement = baseline - loss(probabilities)
        results.append({'후보': name, '감소량': improvement, '학습 자료에 채택': improvement >= threshold})
    assert isclose(results[0]['감소량'], log(4)/3)
    assert [row['학습 자료에 채택'] for row in results] == [True, False]
    return {'계산기 7 더하기 5': result, '비교 기준 손실': baseline, '수업의 채택 문턱': threshold, '후보 결과': results}


if __name__ == '__main__':
    data = {name: work() for name, work in [
        ('11강 어텐션', attention), ('12강 RAG', rag), ('13강 LoRA', lora), ('14강 Toolformer', toolformer)
    ]}
    print(json.dumps(data, ensure_ascii=False, indent=2))
