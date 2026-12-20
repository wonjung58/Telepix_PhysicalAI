from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent/'submission/pdf.py'
src=base.read_text(encoding='utf-8-sig').split('c.save()')[0]
src=src.replace("Path(__file__).parent","base.parent").replace("p/'REPORT.pdf'","here/'REPORT_step10.pdf'").replace(' / 04',' / 07').replace('이번 비교는 고정 지그에서 보정 전체의 효과를 측정했다. 회귀와 삽입 보정 각각의 기여는 분리되지 않았다.','기존 정책에는 접근 시 J1 보정이 포함됐다. 개별 보정과 ACT의 효과는 다음 쪽의 새 배치에서 분리해 비교했다.')
assert "here/'REPORT_step10.pdf'" in src and "p/'REPORT.pdf'" not in src
exec(compile(src,str(base),'exec'))
import csv
def data(name):
 return json.loads((here/(name+'.json')).read_text())
def rows(name):return list(csv.DictReader((here/(name+'.csv')).open(encoding='utf-8')))
s=data('ablation');l=data('lighting');v=data('perception');hist=data('historical')
def score(d):return f"{d['passed']} / {d['n']}"
def interval(d):return '–'.join(f'{x*100:.1f}' for x in d['wilson95'])+'%'
def pair(file,a,b):
 r=next(x for x in rows(file+'_pairs') if {x['a'],x['b']}=={a,b})
 return (r['gain'],r['loss']) if r['a']==a else (r['loss'],r['gain'])
page(5,'05   ABLATION','ACT와 파지 보정은 각각 얼마나 기여했나')
para(125,'시드 50000~50019의 같은 20개 배치에서 7개 정책을 각각 실행했다. ACT 사용군은 가중치를 공유하며 모든 조건에 같은 판정과 16초 제한을 적용했다. 아래 결과는 별도 탐색 실험이며 앞의 100쌍과 합산하지 않았다.')
labels={'pure':'ACT 단독','legacy':'ACT + 기존 보정','place':'ACT + 삽입','wrist':'ACT + 손목','combined':'ACT + 손목 + 삽입','mean':'평균 궤적','mean_corrected':'평균 궤적 + 손목 + 삽입'}
table(166,[['정책','성공','95% Wilson 구간','중심 오차 중앙값']]+[[label,score(s[k]),interval(s[k]),f"{s[k]['xy_median_mm']:.3f} mm"] for k,label in labels.items()],[48,238,310,448])
t(40,388,'각 열은 동일 배치 한 개다. 왼쪽부터 시드 50000~50019 순서로, 청록색은 성공, 회색은 실패를 뜻한다.',9,False,muted)
for i,(k,label) in enumerate(labels.items()):
 y=400+19*i
 t(42,y+11,label,9.2,i==4)
 a=[int(x['success']) for x in rows('ablation') if x['variant']==k]
 assert len(a)==20
 for j,r in enumerate(a):rect(218+17*j,y,14,14,teal if r else '#DCE4EB')
section(565,'어떤 동작을 비교했나')
para(590,'ACT 단독은 시간 평균과 속도 제한을 유지하고 파지 및 삽입 보정을 모두 껐다. 기존 정책에는 접근 시 J1에 최대 +0.004 rad가 추가된다. 손목은 파지 회귀, 삽입은 하강 중 J1에 최대 −0.0019 rad를 적용한다.')
para(636,'평균 궤적은 훈련 100개 시연의 시점별 7축 명령을 평균해 재생하고 마지막 명령을 유지했다. ACT를 호출하지 않으며, 보정형은 전문가 데이터로 학습한 손목 회귀를 그대로 사용한다.')
g,b=pair('ablation','mean_corrected','combined')
u,w=pair('ablation','wrist','combined')
section(693,'ACT가 꼭 필요한가')
end(para(718,f'같은 보정에서 평균 궤적을 ACT로 교체하면 {g}건이 개선되고 {b}건이 악화됐다. 양측 정확 McNemar 검정 p = 0.25로 이 표본에서 우위를 단정하기 어렵다. ACT와 손목 보정에 삽입 보정을 더하면 {u}건이 개선되고 {w}건이 악화됐다. 고정 지그에서 손목 보정과 삽입 보정의 조합이 효과적이었다.'))
page(6,'06   ROBUSTNESS','손목 카메라가 어두워지면 무엇이 무너질까')
para(125,'손목 카메라의 RGB 값에 0.8 또는 1.2를 곱하고 정수 범위로 잘랐다. 원래 검출기는 R > 215, G < 160, B < 75를 만족하는 픽셀에서 윗면을 찾는다. 상대 밝기 방식은 주황색 후보 중 빨강 채널의 99백분위 값 대비 90%를 넘는 픽셀을 사용한다.')
section(195,'1    저장된 검증 영상에서 물체 위치 추정')
para(222,'검증 시연 20개에서 접근 구간 6장씩 사용했다. 각 조건의 120장은 서로 독립인 120개 작업이 아니다. 위치 오차는 유효 검출에서 추정한 XY와 강체 좌표 사이 거리의 중앙값이다.')
def loc(d):
 return f"{d['located']}/120   ·   "+(f"{d['median_mm']:.3f} mm" if d['located'] else '측정 불가')
table(262,[['관측 조건','고정 문턱값    검출 · 오차','상대 밝기    검출 · 오차']]+[[label,loc(v[k]['fixed']),loc(v[k]['relative'])] for k,label in [('original','원본'),('gain0.8','손목 RGB × 0.8'),('gain1.2','손목 RGB × 1.2'),('mount+2mm','장착 X +2 mm'),('mount-2mm','장착 X −2 mm')]],[50,212,390])
para(434,'카메라 위치는 플랜지 좌표계 X축으로 옮겨 영상을 다시 렌더링하고, 추정에는 기존 보정값을 사용했다. 검출이 유지돼도 위치 오차가 약 2 mm까지 커졌다. 이는 조립의 중심 허용치 1.5 mm를 넘는 크기다.')
section(494,'2    새 배치에서 전체 조립 실행')
para(519,'시드 51000~51009에서 정책과 지그는 유지하고 손목 영상만 변경했다. ACT와 검출기 모두 어두운 영상을 받았다. 상대 밝기 방법은 검출기에만 적용했다. 외부 카메라는 동일하다.')
def found(k):return str(sum(int(x['estimates'])>0 for x in rows('lighting') if x['variant']==k))+' / 10'
table(559,[['손목 입력과 검출 방법','유효 추정이 있는 작업','조립 성공','95% Wilson 구간']]+[[label,found(k),score(l[k]),interval(l[k])] for k,label in [('nominal','원본 · 고정'),('dim','RGB × 0.8 · 고정'),('adaptive','RGB × 0.8 · 상대 밝기')]],[49,223,370,445])
g,b=pair('lighting','dim','adaptive')
end(para(692,f'같은 어두운 영상 조건에서 상대 밝기 방식으로 변경해 성공으로 전환된 배치는 {g}개, 실패로 전환된 배치는 {b}개다. RGB 이득 시험은 실제 조명, 그림자, 반사, 센서 잡음을 재현하지 않는다. 색상과 부품 높이 가정은 남아 있으며, 장착 오차에는 별도 카메라 재보정이 필요하다.'))
page(7,'07   AUDIT','조립 깊이와 중심 정밀도를 분리해 평가했다')
para(127,'시드 40086은 깊이 35 mm를 달성하고 안정적으로 멈췄다. 그러나 정착 후 중심은 1.9965 mm 벗어났다. 최종 평면도의 흰 원은 중심 허용 범위, 색 점은 측정된 핀 중심이다.')
pic(here/'failure_review.png',171,285)
section(489,'공차를 바꾸면 성공률은 어떻게 달라지나')
para(515,'기존 100쌍에서 최종 중심 오차만 바꿔 다시 판정했다. 축 기울기, 삽입, 해제, 안정성 등은 유지했다. 1.5 mm는 한쪽 여유 2 mm에서 중심 정렬 여유를 둔 자체 기준이다. 실제 제품의 규격은 별도 확인이 필요하다.')
table(558,[['정책','0.5 mm','1.0 mm','1.5 mm','2.0 mm']]+[[label]+[f"{x}%" for x in hist[k]['pass_counts'].values()] for k,label in [('baseline','기존 정책'),('test','손목 + 삽입 보정')]],[50,210,302,394,488])
section(665,'기존 성공 137건의 원시 궤적 재검사')
para(690,'파지, 상승, 이송, 삽입, 해제, 후퇴가 해당 순서로 관측됐다. 정사각형의 90° 대칭을 고려한 개선 정책 성공군의 최대 회전 오차는 0.324°였다. 지그 높이 0~35 mm 안에 있는 핀 단면의 모서리까지 검사한 최소 벽 여유는 성공군 1.360 mm, 실패 시드 40086에서 0.044 mm였다.')
end(para(755,'추가 회전·여유 검사는 저장된 마지막 60개 자세에 근거한다. 마지막 물리 갱신 직후의 회전은 미저장 상태다. 이 진단은 기존 점수를 바꾸지 않았으며 실제 접촉력과 패드 변형은 측정하지 않았다.'))
c.save()
import pypdf
doc=pypdf.PdfReader(here/'REPORT_step10.pdf')
assert len(doc.pages)==7
print([len(x.extract_text()) for x in doc.pages])
