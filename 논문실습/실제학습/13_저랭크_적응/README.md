# LoRA로 원래 가중치를 보존하며 새 작업 배우기

[← 이전 실습](../12_검색증강생성/README.md) · [자료실 홈](../../../README.md) · [실습 목차](../README.md) · [13강 교재](../../../13강/README.md) · [다음 실습 →](../14_도구_호출/README.md)

## 초록

입력 여섯 개를 출력 여덟 개로 바꾸는 표에는 가중치가 48개 있습니다. 원래 수를 고정하고 작은 행렬 두 개의 수 28개를 학습해 출력에 더할 보정값을 만듭니다. 보정값을 매번 계산할 때와 학습 후 원래 표에 합쳤을 때의 결과를 같은 입력으로 검산합니다.

## 목차

1. 6개 입력을 2개 값으로 모으고 8개 출력의 보정값 구하기
2. 보정이 0에서 출발하는 이유를 확인하고 작은 두 행렬 학습하기
3. 학습에 쓰지 않은 입력 24개로 두 계산 방식 비교하기

## 직접 실험하기

Python과 NumPy를 사용합니다. 이 폴더에서 아래 명령을 실행한 뒤, 새 결과와 교재에 수록한 측정값을 비교하세요. [실행 코드](동결한_변환에_두_줄_학습.py) · [교재의 측정값](훈련결과.json)

```sh
python3 동결한_변환에_두_줄_학습.py --out 나의결과.json
```

## 논문 읽기

LoRA: Low-Rank Adaptation of Large Language Models의 초록, §4.1 식 (3)에서 실습과 관련된 내용을 확인할 수 있습니다. [공식 논문 페이지](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/) · [원문 PDF](https://arxiv.org/pdf/2106.09685v2)
