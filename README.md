# AirDrum Studio 2.1 — 손가락 1·2·3개 에어드럼

웹캠에 주먹을 보여 준 뒤 검지부터 손가락을 펴서 연주합니다. 엄지는 세지 않습니다.

| 손 모양 | 악기 |
|---|---|
| 주먹 | 무음, 다음 타격 준비 |
| 검지 1개 | 킥 (KICK) |
| 검지·중지 2개 | 스네어 (SNARE) |
| 검지·중지·약지 3개 | 심벌 (CYMBAL) |
| 네 손가락 모두 펴거나 다른 조합 | 무음 |

**분류 실험 요약.** 같은 세 손 모양을 직접 촬영한 영상 39편(학습·검증 30편, 별도 테스트 9편)에서 MediaPipe 손 관절 21개를 추출해 PyTorch MLP 세 가지를 비교했습니다. 최종 모델은 **거리 MLP (`geom`)** 이며 별도 테스트 9편을 모두 맞혔습니다(9/9, 정답 확률 평균 81.3%). 촬영 자세 하나씩 빼는 5겹 교차검증에서는 기본 MLP 23/30, 평균 MLP 23/30, 거리 MLP 28/30이었습니다.

## 1. 설치

64비트 **Python 3.12** 를 사용합니다. 모든 명령은 이 README와 [requirements.txt](requirements.txt)가 있는 폴더에서 실행합니다.

```powershell
py -3.12 -m venv "$HOME\airdrum-env"
& "$HOME\airdrum-env\Scripts\python.exe" -m pip install -r requirements.txt
```

이후 `python`은 위 가상환경의 Python입니다(`& "$HOME\airdrum-env\Scripts\python.exe"`). 사용자 폴더 경로에 한글이 있으면 MediaPipe 모델 경로 오류가 날 수 있으니 가상환경을 영문 경로에 둡니다.

## 2. 학습 (전체 재실행)

### Pipeline

1. `python scripts/p1_create_raw_keypoints.py` (원본 영상이 있을 때만)
2. `python scripts/p1_2_post_processing.py`
3. `python scripts/p2_create_dataset.py`
4. `python scripts/p3_train_mlp.py --model geom`
5. `python scripts/p4_predict.py --model geom`

저장소에는 원본 영상 대신 추출한 관절 좌표(`data/raw_keypoints`, `data/test_keypoints`)가 들어 있어 바로 재학습할 수 있습니다.

```sh
python scripts/run_study.py
```

실행 순서는 **p1_2 → p2 → p3 → 교차검증 → p4** 입니다.

| 단계 | 스크립트 | 내용 |
|---|---|---|
| p1_2 | `p1_2_post_processing.py` | 손 검출 프레임과 유효 30프레임 구간 집계 → `results/quality.csv` |
| p2 | `p2_create_dataset.py` | 손목 원점·손 크기 정규화, 30프레임/15프레임 간격 구간, **영상 단위** 학습·검증 분할(시드 42) → `results/split.csv` |
| p3 | `p3_train_mlp.py --model {mlp,mean,geom} --select loss` | 세 MLP 학습. 최고 검증 정확도 에폭 중 검증 손실이 가장 낮은 에폭 저장 → `checkpoints/` |
| 교차검증 | `pose_models.py` | 촬영 자세 하나를 빼는 5겹 교차검증 → `results/pose_models/` |
| 선택 | `run_study.py` | 교차검증 정확도 → 검증 영상 → 검증 구간 → 작은 입력 순으로 선택 → `results/selection.json` |
| p4 | `p4_predict.py --model geom` | 테스트 9편, 구간 확률 평균으로 영상 예측 → `results/geom/test_predictions.csv`, `results/comparison/test_confusion.png` |

단계별로 직접 실행하려면:

```sh
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py --model mlp
python scripts/p3_train_mlp.py --model mean
python scripts/p3_train_mlp.py --model geom
python scripts/pose_models.py
python scripts/compare_models.py
python scripts/p1_2_post_processing.py --test
python scripts/p4_predict.py --model geom
python scripts/compare_models.py --test-model geom
```

원본 영상이 있다면 `data/raw_videos/{KICK,SNARE,CYMBAL}`, `data/test_videos/{KICK,SNARE,CYMBAL}`에 넣고 `python scripts/run_study.py --videos`로 p1(관절 추출)부터 실행합니다.

**보고서의 실험 재현**

| 실험 | 명령 | 결과 위치 |
|---|---|---|
| 실험 1·2 (수업 기본 저장 기준, 검증 6편으로 선택) | `python scripts/run_study.py --select first --criterion val` | 보존본 `results/runs/exp_first` |
| 실험 3 (저장 기준 loss, 검증 6편으로 선택) | `python scripts/run_study.py --select loss --criterion val` | 보존본 `results/runs/exp_loss` |
| 실험 4 · 최종 (loss + 교차검증으로 선택) | `python scripts/run_study.py` | `results/` |
| COUNT 규칙으로 39편 판정 | `python scripts/count_on_videos.py` | `results/count_rule/` |
| COUNT 감도 모의 실험 | `python scripts/check_count_sensitivity.py` | 화면 출력 |
| 보고서 그림 | `python scripts/report_figures.py` | `results/figures/` |

재실행하면 같은 이름의 결과와 가중치를 덮어씁니다. 기존 결과를 유지하려면 사본에서 실행하세요.

## 3. 데모 실행

```sh
python scripts/airdrum.py --mode count      # 손가락 1·2·3개로 양손 연주 (학습 불필요)
python scripts/airdrum.py --mode geom       # 최종 거리 MLP로 연주
python scripts/airdrum.py --no-camera       # 카메라 없이 Z·X·V 키로 소리 확인
python scripts/make_demo.py --model geom --add-val KICK_13 --out demo.mp4   # 테스트 9편 + 오인식 검증 1편, 88초 MP4
```

`make_demo.py`는 관절 좌표만으로 정답·예측 악기·확률·관절 움직임을 표시합니다. 테스트 9편은 모두 맞혀 오인식 장면이 없으므로, `--add-val KICK_13`으로 최종 모델이 학습하지 않은 검증 영상의 오인식을 마지막에 붙이고 화면에 "검증 영상 · 테스트 아님"을 표시합니다. `--show-video`는 원본 테스트 영상이 있을 때만 사용합니다. 조작키는 [연주방법.txt](연주방법.txt)를 참고하세요.

## 4. 결과 요약

### Results

- **Accuracy (최종 거리 MLP `geom`)**: 테스트 9/9 (100%), 자세별 교차검증 28/30 (93.3%)
- **Confusion matrix**: `results/comparison/test_confusion.png`

![Test confusion matrix](results/comparison/test_confusion.png)

| 모델 | 입력 | 파라미터 | 검증 영상 (6) | 자세별 교차검증 (30) | 테스트 (9) |
|---|---|---:|---:|---:|---:|
| 기본 MLP `mlp` | 30프레임 좌표 펼침 1,890 | 250,499 | 6/6 | 23/30 | 9/9 |
| 평균 MLP `mean` | 관절 좌표 시간 평균 63 | 16,643 | 4/6 | 23/30 | – |
| **거리 MLP `geom`** | 세 기준점까지 거리의 시간 평균 63 | 16,643 | 5/6 | **28/30** | **9/9** |

공통: 입력 `[배치, 30, 63]`, 은닉 128·64 + ReLU, Adam 0.001, 배치 16, 30에폭, 시드 42.

- 오류는 대부분 **앞으로 기울이거나 옆으로 돌린 손**에서 손가락을 실제보다 **적게 세는** 방향(스네어→킥 등)이었습니다.
- 거리 MLP가 교차검증에서 틀린 KICK_13·SNARE_14는 촬영 시작 1~2초에 **직전 촬영의 손 모양이 남아** 있었습니다(학습·검증 30편 중 6편이 시작부에서 라벨과 다른 개수로 판정됨, `results/count_rule/videos.csv`).
- 학습 없는 COUNT 규칙도 39편 모두 다수 프레임에서 맞는 개수를 판정했습니다(정답 프레임 비율 학습·검증 91.3%, 테스트 99.8%).
- 한 사람이 한 장소에서 촬영했으므로 다른 사람·환경에서의 정확도는 확인하지 않았습니다.

`python scripts/airdrum.py --check`는 COUNT 판정(새 테스트 31·32·33번 관절 재생 포함), 손 추적, 화면, 음원을 점검합니다. `replay_before.py`, `pose_check.py`는 이전 데이터(주먹·브이·펼친 손)용 스크립트로, 새 데이터 결과에는 사용하지 않았습니다.

## Note

원본 영상(`data/raw_videos`, `data/test_videos`)은 개인정보 때문에 포함하지 않았습니다. 대신 영상에서 추출한 손 관절 좌표(`data/raw_keypoints`, `data/test_keypoints`)를 올려 두었습니다.

## 출처

수업 Final Project 예제의 전신 33점 분류 과정을 손 21점에 맞게 수정했습니다. 드럼 음원은 Lars Muldjord의 MuldjordKit을 FreePats에서 편집한 버전입니다(CC BY 4.0, [credits](assets/kit/credits.txt)). 글꼴 사용 조건은 [assets/art](assets/art)에 있습니다.
