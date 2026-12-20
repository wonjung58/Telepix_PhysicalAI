# Step 10 실험 기록과 재실행

기준 저장소는 [Telepix_PhysicalAI 969fbfe](https://github.com/wonjung58/Telepix_PhysicalAI/tree/969fbfe)다. 추가 실험은 별도 폴더에서 진행했다. 기존 공개본의 가중치, 시드 목록, 평가 기준은 유지했다.

## 결과를 읽는 순서

1. REPORT_step10.pdf 5쪽의 같은 열끼리 비교한다. 기존 100쌍의 38%는 접근 시 최대 +0.004 rad를 더한 ACT다. 단독 ACT를 포함한 20쌍 실험에는 별도 배치를 썼다.
2. assembly_review.mp4는 기존 40001과 40086의 보정 정책 영상에 최종 평면도와 시간별 측정치를 표시한다. 우측 평면도는 최종 상태로 고정했다. 외부 및 손목 영상은 실제 물리 궤적을 렌더링한 기존 비교 영상의 하단이다. 삽입 깊이 표시에서 입구 위쪽은 0으로 제한했다.
3. exposure.mp4는 51000번의 두 궤적을 다시 렌더링한다. 양쪽 손목 입력은 모두 0.8배다. 청록색은 검출 후보를 설명하기 위해 재생 시에만 칠한 것이다. 각 시점의 추정이 정책에 실제로 적용되는지는 파지 구간과 검출 조건에 달렸다.
4. ablation.csv와 lighting.csv는 작업별 오차 및 단계 도달 시각을 담는다. tick60은 1부터 시작하므로 60으로 나누면 초다. estimates는 사용 가능했던 손목 추정 횟수다. 보정 스위치를 끈 ACT도 동일한 추론 경로를 유지하기 위해 추정값을 계산할 수 있으며 그 값은 명령에 반영되지 않는다.
5. *_pairs.csv에서 a에서 b로 바꿀 때 실패→성공은 gain, 성공→실패는 loss다. exact_p는 다른 결과가 난 쌍에 대한 양측 이항 검정값이다. 다중비교 보정 없이 탐색 목적으로 제공한다. 같은 정책의 시드별 단일 실행이며 학습을 여러 번 반복한 실험은 아니다.

## 실험 설계

- protocol.json은 50000~50019의 ACT 5조건을 실행 전에 고정했다. 손목만 켜는 경우와 삽입만 켜는 경우에는 기존 접근 보정을 적용하지 않는다. 모든 조건에 공통으로 시간 평균, 제한속도, 60 Hz 보간을 사용한다.
- controls.json은 위 비교를 시작한 후 추가한 대조 실험이다. 같은 시드를 사용하고 별도 실행 전에 설정을 고정했다. 훈련 100개에서 30 Hz 명령의 시점별 평균을 구해 385개 이후 마지막 값을 유지한다. 평균 궤적에 손목 보정을 붙인 방식에도 학습한 회귀 모델이 포함된다. ACT의 가중치를 읽지 않는다.
- lights.json은 51000~51009의 별도 실험 계획이다. 상대 밝기 검출기는 검증 영상의 진단 결과로 설계했다. 카메라 위치 ±2 mm 실험은 검증 자세에서 관측만 바꾼 시험이다. 손목 영상 이득 0.8 조건은 물리 조립까지 수행했다. 실제 광원 변화나 다른 물체 색으로 일반화된다는 근거는 없다.
- 평가에 사용한 모든 시드는 향후 독립적인 최종 평가에 다시 사용하지 않는다. 원본의 11조건을 변경하지 않고 작업 순서와 사각형 벽 여유를 별도로 점검했다. 순서 검사는 각 사건이 시간 순으로 한 번 이상 나타나는지 확인한다. 접촉 연속성, 힘, 패드 변형까지 보장하지 않는다.
- 관절 명령 전 poses와 명령 후 metrics는 한 틱 차이가 난다. 감사에서는 인덱스를 맞춰 겹치는 959개 시점을 비교한다. 해제 후 61개 관측 중 자세가 저장된 60개로 최종 회전과 최소 여유를 계산한다. 강체 직육면체의 꼭짓점과 높이 0, 35 mm에서 모서리의 교점을 구하고 구멍 반폭 16 mm에서 가장 큰 절대 X 또는 Y 편차를 뺀다. 삽입 근처에서만 여유를 기록한다. 자기 충돌은 저장된 시뮬레이터 판정값을 사용한다.

## 로컬 실행

기준 경로는 C:\RobotLab이다. 원본은 submission\peg-in-hole, 추가 파일은 step10에 둔다. 원본 README에 따라 모델과 workcell.usda를 생성해 둔다. 실행 환경은 isaac, env, 별도 CUDA Python이다. 세 배치 파일의 POLICY_PY는 이 PC에 맞춘 값이다. 다른 PC에서는 Python 및 Isaac 설치 경로를 바꾸고 사용권에 동의한 경우에만 실행한다. 해시는 이 실험의 정확한 소스와 장면을 확인한다. 다른 장면으로 실행하려면 별도 실험 폴더에서 새로운 설정 파일을 생성하고 비교 가능한 조건을 기록한다.

```powershell
Set-Location C:\RobotLab
.\env\Scripts\python.exe step10\check.py
.\env\Scripts\python.exe step10\audit.py --historical
.\step10\run.bat
.\step10\control.bat
.\step10\light.bat
.\env\Scripts\python.exe step10\audit.py
.\env\Scripts\python.exe step10\audit.py --lighting
.\env\Scripts\python.exe step10\perception.py
.\env\Scripts\python.exe step10\movie.py
.\env\Scripts\python.exe step10\exposure_video.py
.\env\Scripts\python.exe step10\report10.py
```

기존 JSON과 NPZ가 모두 있으면 해당 시드를 건너뛴다. 처음부터 실행하려면 결과 폴더가 없는 사본을 쓴다. --historical과 movie.py에는 step85의 기존 물리 원시 기록이, perception.py에는 step6/raw와 episodes의 검증 자료가 필요하다. mean.npy는 훈련 자료에서 mean.py로 생성했다. report10.py는 로컬 submission/pdf.py와 submission/tools의 ReportLab, pypdf 및 맑은 고딕을 사용한다. 첨부용 ZIP은 리포트와 동영상만 포함한다.

