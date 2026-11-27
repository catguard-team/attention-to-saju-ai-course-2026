# Toolformer의 원리로 계산기를 부를 질문 고르기

[← 이전 실습](../13_저랭크_적응/README.md) · [자료실 홈](../../../README.md) · [실습 목차](../README.md) · [14강 교재](../../../14강/README.md)

## 초록

방송실에서 숫자 두 개의 합을 묻기도 하고, 같은 번호가 적힌 카드의 담당 부서를 묻기도 합니다. 질문마다 계산기를 쓴 경우와 쓰지 않은 경우를 비교해, 다음 낱말을 맞히는 데 도움이 된 호출을 선별합니다. 그런 다음 훈련 질문에 없던 피연산자 10을 넣어 배운 규칙을 시험합니다.

## 목차

1. 더하기와 큰 수 고르기를 호출 후보로 만들기
2. 호출 없음·결과 없는 호출·결과가 있는 호출에서 다음 낱말의 손실 비교하기
3. 남긴 호출을 적용하고 평가 질문 18개의 첫 답 낱말 다시 채점하기

## 직접 실험하기

Python 표준 라이브러리를 사용합니다. 이 폴더에서 아래 명령을 실행한 뒤, 새 결과와 교재에 수록한 측정값을 비교하세요. [실행 코드](계산기_호출을_골라_배우기.py) · [교재의 측정값](훈련결과.json)

```sh
python3 계산기_호출을_골라_배우기.py --out 나의결과.json
```

## 논문 읽기

Toolformer: Language Models Can Teach Themselves to Use Tools의 §2, Table 3 오른쪽과 바로 뒤의 산술 해설에서 실습과 관련된 내용을 확인할 수 있습니다. [공식 논문 페이지](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) · [원문 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/d842425e4bf79ba039352da0f658a906-Paper-Conference.pdf)
