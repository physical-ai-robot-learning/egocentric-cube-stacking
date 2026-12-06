# 착용형 그리퍼로 기록한 양손 큐브 쌓기
이정환 · 테크니컬 리포트 · 2026년 12월 6일

## 초록
사람과 로봇의 팔 구조와 카메라 시점이 다를 때, 사람의 쌓기 시연으로 무엇을 학습할 수 있을까? 세 큐브를 여섯 가지 순서로 쌓는 시연을 기록하고, 양손의 미터 단위 궤적을 복원해 두 행동 표현을 평가했다. 첫 모델의 평가용 사람 시연 26개에서 30스텝 뒤 손끝 위치 오차 중앙값은 전체 5.7 mm, 움직이는 구간 39.9 mm였다. 이후 모델은 사람 시연으로 사전학습하고 로봇 에피소드 312개로 미세조정했다. 운영자는 실기에서 세 큐브를 모두 쌓는 것을 관찰했다. 이 실기 관찰에는 시도 횟수와 영상이 남아 있지 않다. [1, 2]

![사람이 세 가지 순서로 큐브를 쌓는 장면](../media/demo_three_orders.gif)
그림 1. 착용형 그리퍼를 낀 사람의 시연을 머리 쪽 카메라에서 본 장면. 원본 애니메이션은 2배속이며, 세 에피소드 중 두 개는 학습용이고 한 개는 평가용이다.

## 시연에서 로봇 행동까지
BrikHMP18의 HandUMI 설계를 바탕으로 양손 그리퍼를 조립하고 손목에 IMU를 추가했다. 양쪽 손목 카메라로 주변 장면의 움직임을 기록하고, 엔코더로 턱의 벌어짐을 측정했다. 별도의 카메라로 전체 작업대를 촬영했다. MASt3R-SLAM으로 손목 움직임을 복원한 뒤 에피소드별 관성 측정으로 길이 척도를 추정했다. 로봇 없이 시연을 모을 수 있는 대신, 사람과 로봇 사이의 좌표계와 시각 입력을 맞춰야 한다. [1, 5, 6]

원본 에피소드 349개 중 284개가 동기화 기준을 통과했다. 자세·턱 신호와 품질 기준까지 적용해 259개를 남겼고, 여기서 양손 시퀀스 561개를 얻었다. 같은 에피소드에서 나온 시퀀스는 모두 같은 분할에 넣었다. 학습에는 233개, 평가에는 26개의 원본 에피소드를 사용했다. 여섯 가지 쌓기 순서가 학습에 모두 포함되며, 한 사람이 한 환경에서 촬영했다. [1, 3]

<!-- page -->

## 움직이는 구간을 따로 평가한 이유
1세대 파이프라인에서는 시연을 로봇의 관절 목표로 변환하고 X-VLA를 학습했다. 30만 스텝 체크포인트를 399개 시작점에서 평가해 양팔 표본 798개를 얻었다. 예측 관절을 순기구학으로 변환해 손끝 위치를 비교했다. 30스텝 뒤 실제 시연 변위가 20 mm 이상인 팔 표본 187개를 움직임 집합으로 정의했다. 멈춰 있는 시간이 긴 작업에서는 이 구분이 평균적인 예측 성능의 해석을 바꾼다. [1, 2, 7]

| 평가 지표 | 전체 팔 표본 | 움직이는 팔 표본 |
|---|---|---|
| 손끝 오차 중앙값 · 1스텝 | 1.5 mm | 11.2 mm |
| 손끝 오차 중앙값 · 30스텝 | 5.7 mm | 39.9 mm |
| 정책의 관절 평균절대오차 · 30스텝 | 0.97° | 6.59° |
| 정지 예측의 관절 평균절대오차 · 30스텝 | 0.51° | 8.68° |

전체 표본에서는 정지 예측의 관절 오차가 더 작지만, 움직이는 구간에서는 학습 정책이 앞선다. 지시문을 여섯 순서로 바꿔 넣었을 때 정답 지시문의 평균 순위는 3.55위였고 무작위 기대값은 3.5위였다. 지시문에 따라 출력이 변해도 실제 쌓기 순서를 더 정확히 예측한다고 보기 어렵다. [2, 4]

## 로봇으로 전이된 부분
2세대는 행동을 상대 직교좌표로 표현했다. 로봇 에피소드 312개를 쓴 단일 시드 실험에서 200스텝의 학습 손실은 처음부터 학습하면 0.945, 사람 시연으로 초기화하면 0.244였다. 5만 5천~6만 스텝에서는 손실 비가 0.984까지 가까워졌다. 별도의 150개 에피소드 실험에서는 사람 시연 초기화의 기하 점수가 10% 개선됐지만, 평가 에피소드 10개 모두 두 모델의 미세조정에 쓰였다. 독립적인 로봇 데이터에서의 이득은 이 결과로 추정할 수 없다. [4]

운영자가 관찰한 완전한 쌓기는 미세조정한 정책이 일부 실기 실행에서 작업을 끝냈다는 증거다. 초기화 방법별 성공률을 비교하려면 미세조정에 쓰지 않은 큐브 배치에서 두 정책을 같은 조건으로 실행하고, 실패와 리셋을 포함해 모든 시도를 기록해야 한다. 공개 자료에는 데이터 분할, 예측 지표와 실기 실행 기록이 있다. 원본 데이터와 체크포인트는 미공개이며 구현의 연구 목적 접근은 저장소에 문의할 수 있다. [1–4]

<!-- page -->

## 참고문헌 및 실험 자료

1. [Lee, J. H. Dataset, wearable capture, splitting and evaluation protocol.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/results.md)

2. [Lee, J. H. Predictions at 300k steps. Held-out metric record.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/eval/300000.json)

3. [Lee, J. H. Source-episode split index.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/results/split_index.json)

4. [Lee, J. H. Transfer experiments, baselines and evidence audit.](https://github.com/physical-ai-robot-learning/egocentric-cube-stacking/blob/main/docs/FINAL_CLAIMS.md)

5. [BrikHMP18. HandUMI wearable parallel-jaw gripper. Hardware design.](https://github.com/murobotics-ai/handumi-hw)

6. [Murai, R., Dexheimer, E. and Davison, A. J. MASt3R-SLAM. CVPR, 2025.](https://github.com/rmurai0610/MASt3R-SLAM)

7. [LeRobot. X-VLA base model and model card.](https://huggingface.co/lerobot/xvla-base)
