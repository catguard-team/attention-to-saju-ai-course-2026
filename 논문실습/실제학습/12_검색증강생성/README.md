# 검색증강생성으로 바뀐 동아리 공지 읽기

[← 이전 실습](../11_트랜스포머/README.md) · [자료실 홈](../../../README.md) · [실습 목차](../README.md) · [12강 교재](../../../12강/README.md) · [다음 실습 →](../13_저랭크_적응/README.md)

## 초록

도서부가 화요일에 모입니다. 공지에서 장소만 서쪽방으로 고친 뒤 같은 질문을 다시 넣습니다. 두 낱말을 생성하는 동안 문서별 확률을 언제 합산하는지 따라가며, 모델이 바뀐 장소와 그대로인 요일을 모두 맞혔는지 확인합니다.

## 목차

1. 네 동아리 문서에서 질문에 맞는 자료 검색하기
2. RAG-Sequence와 RAG-Token이 방과 요일의 확률을 계산하는 순서 비교하기
3. 모델 가중치를 고정하고 공지의 장소만 바꿔 다시 시험하기

## 직접 실험하기

Python과 CPU용 PyTorch를 사용합니다. 이 폴더에서 아래 명령을 실행한 뒤, 새 결과와 교재에 수록한 측정값을 비교하세요. [실행 코드](검색과_생성_함께_학습.py) · [교재의 측정값](훈련결과.json)

```sh
python3 검색과_생성_함께_학습.py --out 나의결과.json
```

## 논문 읽기

Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks의 §2.1~2.4에서 실습과 관련된 내용을 확인할 수 있습니다. [공식 논문 페이지](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) · [원문 PDF](https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf)
