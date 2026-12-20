# A0912와 Robotiq 2F-85를 이용한 Peg-in-Hole 조립

## ?? ?? ??

| ?? | ?? ?? | ?? |
|---|---|---|
| Step 10 ? ACT? ??? ?? | ?? ???? ACT ?? 2/20, ????? ?? ?? 20/20, ?? ??? ?? ?? 17/20 | [7? ???](experiments/step10/REPORT_step10.pdf) ? [????? ??](experiments/step10/assembly_review.mp4) ? [?? ?? ??](experiments/step10/exposure.mp4) |
| Step 11 ? ??? ?? ?? | ?? ?? ??? 28 mm?? ?? ? ??? ??? ?? 12.54 mm | [?? ??](experiments/step11/README.md) ? [???](experiments/step11/gripper.png) |
| Step 12 ? ? Hole ?? ?? | ?? ?? ?? ?? ACT 6/6, ??? ?? 0/6, ?? ?? 5/6 | [?? ??](experiments/step12/README.md) ? [???](experiments/step12/tracking.png) ? [24? ??](experiments/step12/results.csv) |

?? ??? ??? ??? [experiments](experiments)? ??. ?? ????? ?? ??? ???? ??? ????. ?????? ?? ?? ????? RobotLab/submission/peg-in-hole? ???? experiments ??? step10, step11, step12? RobotLab ?? ??? ????. ? ?? README?? ?? ?? ??? ?? ??? ??? ? ??.


[결과 보고서 PDF](REPORT.pdf) · [파지 보정 성공 영상](step85/videos/improved.mp4) · [삽입 후 실패 영상](step85/videos/failure.mp4) · [시드별 비교표](evidence/paired.csv)

Isaac Sim에서 IK 전문가의 시연으로 ACT를 학습했다. 같은 초기 배치 100개에서 기존 ACT는 **38회**, 손목 영상 보정과 삽입 보정을 추가한 ACT는 **99회** 성공했다. 두 영상은 위쪽에 기존 ACT, 아래쪽에 보정 정책을 표시한 물리 시뮬레이션 기록의 재렌더링이다.

|기존 ACT|보정 정책|배치 수|
|---|---|---:|
|성공|성공|38|
|실패|성공|61|
|성공|실패|0|
|실패|실패|1|

![정책별 성공률과 위치 오차 분포](evidence/comparison.png)

- 두 정책은 같은 ACT 가중치를 사용한다. 손목 RGB에서 주황색 페그의 윗면을 검출하고 훈련 이미지 600장으로 맞춘 회귀 모델로 파지 구간의 팔 6축 목표를 보정한다. 그리퍼는 ACT가 제어한다. 삽입 시 관절 목표에 −0.0019 rad 보정도 적용했다. 61%p 개선은 두 보정을 함께 적용한 결과다.
- 해제 후 중심 오차 ≤ 1.5 mm, 축 기울기 ≤ 1°, 삽입 깊이 ≥ 33 mm, 이동량 ≤ 0.3 mm를 모두 만족해야 한다. 시드 40086에서는 깊이 35 mm에 도달했지만 최종 중심 오차가 약 1.997 mm였다.
- 훈련 10000–10099, 검증 20000–20019, 최초 ACT 평가 30000–30099, 최종 비교 40000–40099로 분리했다. 최초 평가의 20/100은 다른 표본에서 얻은 값이다. 최종 비교 시드도 이미 평가에 사용했으므로 이후 개발의 독립 평가에는 새 시드를 배정해야 한다.
- 고정된 카메라와 색상, 평행 이동하는 두 손가락으로 근사한 그리퍼, 고정 마찰 조건을 사용했다. 실제 링크의 유격과 패드 변형, 조명 변화 및 실기 성능은 검증하지 않았다.

## 1. 저장된 실험 검증

Windows PowerShell에서 저장소 루트로 이동한다. 아래 검증은 Python 표준 라이브러리만 사용하며 시뮬레이션을 실행하지 않는다. 검증에 assert를 사용하므로 Python 최적화 옵션을 끄고 실행한다.

```powershell
py -3.11 verify_results.py
```

[release.json](release.json)은 배포본 파일의 SHA-256 목록이다. [원본 실험 해시](evidence/digest.json)는 경로 이식과 모델 재생성 전의 기록이다. 검증기는 두 정책의 초기 위치·회전, 시드 분리, 설정과 성공 판정을 대조한다. 원본 결과는 evidence에 보존하고 재실행 결과는 step85에 기록한다.

## 2. Windows 실행 환경

Isaac Sim 6.3.0의 python.bat이 있는 설치 경로와 CUDA 지원 NVIDIA GPU가 필요하다. Isaac Sim을 먼저 실행하여 사용권 동의와 초기 설정을 마친다. 물리 시뮬레이션은 Isaac Python, 렌더링은 Python 3.11, 추론은 Python 3.10에서 실행한다. 실행 세션마다 ISAAC_ROOT를 실제 설치 경로로 설정한다.

```powershell
$env:ISAAC_ROOT = 'C:\isaacsim'
py -3.11 -m venv .render
.\.render\Scripts\python.exe -m pip install -r requirements-step5.txt
py -3.10 -m venv .policy
.\.policy\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.policy\Scripts\python.exe -m pip install numpy==1.26.4 scipy==1.15.3
.\.render\Scripts\python.exe prepare.py
```

prepare.py는 [모델 목록](assets.json)의 고정 버전 파일을 내려받아 해시를 검사하고 USD를 생성한다. 최초 추론 시 torchvision이 ResNet-18 ImageNet 가중치를 다운로드할 수 있다. 기존 환경을 사용하려면 RENDER_PY와 POLICY_PY에 각각 python.exe의 절대 경로를 설정한다.

## 3. 단일 실행과 최종 비교 재현

먼저 전문가를 한 번 실행해 workcell.usda를 생성한다. 화면으로 볼 때는 첫 명령 끝에 --gui를 붙인다. 두 번째 명령은 검증 시드 20000 한 건을 실행한다.

```powershell
.\simulate.bat expert single.json
.\simulate.bat policy smoke.json
```

배포된 가중치와 설정을 유지하고 다음 명령을 순서대로 실행한다. 기존 시드별 JSON은 건너뛰므로 처음부터 다시 측정하려면 새 작업 사본을 사용한다. 하드웨어와 시뮬레이터 버전에 따라 접촉 결과가 달라질 수 있다.

```powershell
.\simulate.bat policy baseline_plan.json
.\simulate.bat policy test_plan.json
.\.render\Scripts\python.exe step85\report.py final
.\.render\Scripts\python.exe step85\paired.py
.\.render\Scripts\python.exe step85\video.py
```

step85의 baseline.csv, results.csv, paired.csv와 comparison.png에서 결과를 확인한다. 영상 재생성 시 기존 videos 폴더를 별도 보관한다. 배포본의 대표 사례는 40001과 40086이다.

## 4. 데이터 재생성 및 재학습

가중치와 통계가 갱신되므로 별도의 사본에서 2절과 전문가 단일 실행까지 마친 뒤 진행한다. 배포본의 최종 평가에는 해시 검사가 적용된다. 재학습 모델은 검증 세트로 먼저 비교한다. 원시 RGB와 LeRobot 데이터셋은 용량상 제외했다. RGB 배열만 약 68 GB이며 변환본, 특징 캐시와 체크포인트 공간이 추가로 필요하다.

```powershell
.\simulate.bat expert step6\collect.json
.\.render\Scripts\python.exe step6\render.py
py -3.11 -m venv .dataset
.\.dataset\Scripts\python.exe -m pip install -r step6\requirements.txt
.\.dataset\Scripts\python.exe step6\export6.py
.\.dataset\Scripts\python.exe step6\audit6.py
.\.policy\Scripts\python.exe step7\features.py
.\.policy\Scripts\python.exe step7\train.py
.\.policy\Scripts\python.exe step7\evaluate.py
.\.render\Scripts\python.exe step85\wrist.py
.\simulate.bat policy validate.json
.\simulate.bat policy validate2.json
.\.render\Scripts\python.exe step85\report.py
```

물리 240 Hz, 제어 60 Hz, 기록 30 Hz를 구분한다. [데이터 검사 기록](step6/audit.json)은 훈련 100회와 검증 20회, 총 46,200개 시점을 다룬다. 학습은 LeRobot 변환과 대조한 원본 배열에서 두 RGB 시점의 고정 ResNet 특징과 관절 상태를 읽는다. 정규화 통계는 훈련 세트에서 계산한다. [학습 곡선](step7/curve.png)과 [오프라인 지표](step7/metrics.json)는 폐루프 성공률과 구분한다.

## 구현과 출처

- robot.py, motion.py, expert.py, cell.py가 로봇, IK, 전문가 동작과 물리 환경을 구성한다. capture.py와 dataset.py는 렌더링과 동기화를 담당한다.
- step6은 데이터 변환, step7은 [ACT](https://github.com/tonyzhaozh/act) 기반 자체 PyTorch 구현, step8은 기존 정책 추론, step85는 손목 보정과 동일 배치 비교를 담당한다.
- 로봇 모델 출처는 [Doosan Robotics](https://github.com/DoosanRobotics/doosan-robot2)와 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)다. 각 모델의 원본 라이선스와 [torchvision](https://github.com/pytorch/vision) 사전학습 가중치의 이용 조건을 확인한다. 데이터 포맷은 [LeRobot](https://github.com/huggingface/lerobot)을 사용했다.
