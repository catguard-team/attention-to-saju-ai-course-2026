# 어텐션에서 사주팔자 AI까지

**생성형 인공지능의 원리와 응용**

박성모의 15시간 유튜브 강의를 따라가는 수업 자료입니다. 16개 강의에서 초등 수학부터 시작해 기계가 오차를 줄이는 과정을 배우고, 트랜스포머·RAG·LoRA·Toolformer 논문 네 편의 원리를 작은 모델로 직접 실험합니다.

<!-- course-navigation:start -->
[전체 초록](#전체-초록) · [전체 목차](#전체-목차) · [전체 교재](전체교재/README.md) · [네 논문 원문과 실습](논문실습/README.md) · [유튜브에서 1~16강 이어 보기](https://www.youtube.com/playlist?list=PLQbeY3VN6z70)

## 전체 초록

학교 방송반의 민서는 지우가 첫 소리를 낼 때부터 마지막 소리를 마칠 때까지 시간을 잽니다. 민서는 원고를 읽는 데 몇 초가 걸릴지 먼저 적고, 실제 녹음이 예상보다 몇 초 일찍 끝났는지 또는 늦게 끝났는지 셉니다. 작은 수로 기울기를 계산해 예측을 고친 다음, 연습에 쓰지 않은 녹음으로 기계가 배웠는지 검증합니다.

각 낱말의 정보를 어느 비율로 섞을지 계산하는 어텐션, 공지를 찾아 읽는 RAG, 작은 두 행렬을 학습하는 LoRA, 계산기를 부르는 Toolformer를 논문 원문과 작은 실험으로 따라갑니다. 사주팔자 AI 사례에서는 입력과 달력 규약으로 확인할 수 있는 계산값, 별도의 근거가 필요한 해석을 구별합니다. 강의를 본 뒤에는 작은 모델의 결과를 직접 계산하고, 새 자료로 시험해 어느 조건에서 그 답이 나왔는지 설명할 수 있습니다.

## 전체 목차

| 강의 | 수업에서 풀 질문 | 영상 |
| --- | --- | --- |
| [1강 · 인공지능의 출발](1강/README.md) | 연구자들은 언제부터 기계의 지능을 연구했고, 기대와 지원은 왜 달라졌을까요? | [영상 보기](https://www.youtube.com/watch?v=ib3imqwPFsA) |
| [2강 · 기계가 배우는 방식](2강/README.md) | 컴퓨터가 정답을 받아 배우는 경우와, 정답 없이 규칙을 찾는 경우는 어떻게 다를까요? | [영상 보기](https://www.youtube.com/watch?v=hfawWtdyDQQ) |
| [3강 · 예측과 오차](3강/README.md) | 낭독 시간을 짧게 예상했는지 길게 예상했는지 어떻게 알고, 다음 예측은 어떻게 고칠까요? | [영상 보기](https://www.youtube.com/watch?v=KRCdqLLEJh4) |
| [4강 · 처음 듣는 녹음으로 시험하기](4강/README.md) | 처음 보는 원고에서도 예측이 맞는지 알려면 자료를 어떻게 나눠야 할까요? | [영상 보기](https://www.youtube.com/watch?v=KlTVc-VlAvA) |
| [5강 · 원고를 나누는 경계](5강/README.md) | 같은 원고를 놓고 직선, 결정 트리, 여러 모델은 각각 어떻게 부서를 고를까요? | [영상 보기](https://www.youtube.com/watch?v=3LnBk9PHxaw) |
| [6강 · 어느 부서에 보낼까, 몇 초를 비울까](6강/README.md) | 세 부서 중 한 곳을 고르는 일과 낭독 시간을 수로 예측하는 일을 어떻게 구별할까요? | [영상 보기](https://www.youtube.com/watch?v=ceqNbWM3Tzk) |
| [7강 · 신경망과 미분](7강/README.md) | 신경망의 연결 하나를 바꾸면 최종 오차는 얼마나 달라질까요? | [영상 보기](https://www.youtube.com/watch?v=bCQeJ40kvOM) |
| [8강 · 기계를 얼마나 움직이고 무엇을 남길까](8강/README.md) | 학습률·규제·배치 정규화는 무엇을 바꾸며, 어떤 조건이 좋은지 어떻게 시험할까요? | [영상 보기](https://www.youtube.com/watch?v=eljx--bO9Aw) |
| [9강 · GPU·CUDA와 데이터의 모양](9강/README.md) | 그림과 시계열 자료의 모양은 계산 순서와 병렬 처리에 어떤 영향을 줄까요? | [영상 보기](https://www.youtube.com/watch?v=F-uzGnOBwbw) |
| [10강 · 바둑판과 두 장의 상장](10강/README.md) | 바둑의 실제 기보와 과학상의 공식 기록에서 인공지능이 한 일을 어떻게 확인할까요? | [영상 보기](https://www.youtube.com/watch?v=FKQeGpzhXpk) |
| [11강 · 어텐션 (Attention)](11강/README.md) | 한 낱말을 해석할 때 다른 낱말에서 정보를 몇 몫씩 가져올까요? | [영상 보기](https://www.youtube.com/watch?v=IaL9vDPJvSY) |
| [12강 · 공지가 바뀌면 답도 바뀔까요](12강/README.md) | 검색한 공지의 방이나 요일이 바뀌면 생성 모델의 답도 따라 바뀔까요? | [영상 보기](https://www.youtube.com/watch?v=Xcb_gwV92-c) |
| [13강 · 큰 변환을 그대로 두고 작은 두 표를 배우는 로라](13강/README.md) | 기본 가중치는 고정한 채 두 개의 작은 행렬만 학습하면 무엇이 달라질까요? | [영상 보기](https://www.youtube.com/watch?v=Mi6nuHZGY8o) |
| [14강 · 계산기를 부르는 법을 배운 언어 모델](14강/README.md) | 계산기를 부른 경우와 부르지 않은 경우를 비교해, 도움이 된 호출을 어떻게 고를까요? | [영상 보기](https://www.youtube.com/watch?v=xg-aZqxRni0) |
| [15강 · 사주팔자 AI의 입력에서 설명까지](15강/README.md) | 계산 결과와 그에 붙인 해석을 어떻게 나누고, 설명의 근거를 어디에서 확인할까요? | [영상 보기](https://www.youtube.com/watch?v=vK1RkKuWeDg) |
| [16강 · 답을 받은 사람이 확인할 수 있는 것들](16강/README.md) | 답을 받은 사람이 자료·계산·실험 조건을 따라가 같은 결과를 확인하려면 무엇이 필요할까요? | [영상 보기](https://www.youtube.com/watch?v=ltWDip603tA) |

## 자료실 구성

- **1강부터 16강**까지 각 폴더에서 강의 슬라이드, 교안, 실제 슬라이드 이미지가 담긴 강의 대본을 찾을 수 있습니다.
- **전체교재**에는 16강의 자료를 순서대로 묶는 통합본을 모읍니다. 각 자료의 형식과 준비 상태는 해당 폴더에서 확인하세요.
- **논문실습**에서는 논문 네 편의 공식 원문, 손계산 예제, 직접 실행하는 학습 코드와 결과를 볼 수 있습니다.
<!-- course-navigation:end -->

## 연락처

[<img src="assets/course-email-button.png" width="144" height="32" alt="박성모 이메일">](assets/course-contact.png)

## 공식 링크

- [사주팔자 AI](https://mobidicsaju.com)
- [사주팔자 전화상담](https://gptsaju.ai)
- [박성모 인스타그램 · @lucid_mo](https://www.instagram.com/lucid_mo/)
- [박성모 유튜브 · @lucid_mo](https://www.youtube.com/@lucid_mo)

## 강의자료 이용 조건

자체 제작한 강의 슬라이드, 교안, 강의 대본은 비영리 목적으로 이용·수정·공유할 수 있습니다. 원본 또는 수정본을 공유할 때는 **강의 작성자 박성모**를 표기하고, [공식 저장소](https://github.com/catguard-team/attention-to-saju-ai-course-2026)와 [CC BY-NC 4.0 라이선스](https://creativecommons.org/licenses/by-nc/4.0/deed.ko) 링크를 함께 남겨 주세요. 수정했다면 변경한 사실도 밝혀 주세요. 원본과 재가공본의 상업적 판매 및 유료 강좌 상품에 포함하는 이용에는 별도 허락이 필요합니다.

외부 논문과 제3자 자료에는 각 권리자의 이용 조건이 적용됩니다.
