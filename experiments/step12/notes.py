from pathlib import Path
import csv,numpy as np
p=Path(__file__).resolve().parent
rows=list(csv.DictReader((p/'results.csv').open()))
s=['# Hole 위치의 영상 기반 추종 실험','',
'Peg는 같은 곳에 두고, 중심 550 mm 기준 지그 X만 변경했다. 시연 위치는 −24, −18, −12, −6, +6, +12, +18, +24 mm였다. 모든 위치에서 실제 IK 전문가 시연 1개씩 수집했다. 보간 평가 위치 6개에서 각 방법을 한 번씩 실행했다. 시드 번호는 기록 ID이며 위치는 명시적으로 배정했다.','',
'외부 카메라에서 파란 지그 픽셀의 평균 영상 좌표 (u,v)를 추출했다. 기존 장면의 네 벽을 물리 지그와 같은 양만큼 평행 이동해 초기 RGB를 렌더링했다. 학습과 추론은 이미지 특징을 받는다. 반대 영상 조건에서는 동일한 장면과 모델에 반대편 지그의 영상 특징을 제공한다.','',
'신규 소형 ACT 변형은 시간 구간과 지그 영상 특징을 입력으로 받아 훈련 평균 궤적에 더할 32개 시점의 7차원 명령 잔차를 생성한다. 조건부 변분 학습, 1층 Transformer 디코더, 폭 32, 잠재 차원 8, 2200 업데이트를 사용했다. 추론 시 잠재값은 0이다. 초기 영상으로 전체 궤적을 생성하며 모든 조건에 같은 속도 제한과 보간을 적용한다. 이번 시험에는 별도 손목·삽입 보정을 사용하지 않았다. 기존 Step 7 ACT 가중치를 직접 시험한 결과와 구분된다.','',
'|방법|성공|목표 추종 기울기|최종 중심 오차 중앙값|','|---|---:|---:|---:|']
for k in ['mean','act','swap','linear']:
 a=[r for r in rows if r['method']==k]
 x=np.array([float(r['hole_x_mm']) for r in a]);y=[float(r['command_x_mm']) for r in a]
 s.append(f"|{k}|{sum(int(r['success']) for r in a)}/6|{np.polyfit(x,y,1)[0]:.3f}|{np.median([float(r['error_mm']) for r in a]):.3f} mm|")
s+=['','기울기 1은 Hole 이동량만큼 삽입 목표 TCP가 이동함을 뜻한다. 전문가 삽입 종료 시점 9.7초의 목표 관절각에서 순기구학으로 계산했다. 성공은 기존 11조건을 사용한다. 실제 TCP 및 Peg 위치, 실패 사유는 results.csv에 있다.','',
'이 결과는 고정된 Peg와 카메라에서 초기 영상에 보이는 지그의 한 축 위치 변화에 대한 증거다. 지그가 동작 도중 움직일 때의 폐루프 대응, 새로운 색상, Y방향 및 훈련 범위 밖의 일반화는 별도 평가가 필요하다. 선형 회귀도 같은 입력으로 대부분 성공하므로 Transformer 고유의 필요성을 입증하는 표본으로 쓰기 어렵다.','',
'로컬 재현 순서는 go.bat train → 렌더 환경에서 images.py → CUDA 환경에서 fit.py → go.bat eval → linear.py → Isaac Python에서 sim_linear.py eval → 렌더 환경에서 report.py와 notes.py 순서다. 같은 폴더에서 재실행하면 기존 결과를 덮어쓴다.']
(p/'README.md').write_text('\n'.join(s),encoding='utf-8-sig')

