# πai — Chess AI

**Designed & made by Lee Seong Jun (이성준)**

브라우저에서 바로 두는 체스 AI. 체스 원칙(중앙 장악·전개·킹 안전·폰 구조·열린 파일·엔드게임 킹 활성화)을
지식으로 내장하고, 신경망이 self-play로 계속 성장합니다.

## 구조
| 파일 | 역할 |
|---|---|
| `index.html` | 웹 대국 페이지 (GitHub Pages로 배포) |
| `pi_knowledge.py` | 체스 지식 평가 함수(선생님) + 인코더 |
| `pi_train.py` | 지식 증류 → self-play → 승격 테스트 → ONNX 출력 |
| `pi_colab.ipynb` | Colab에서 학습을 한 번에 실행 |
| `models/` | 학습된 `pi_value.onnx` |
| `.github/workflows/` | 자동 테스트(`test.yml`), 자동 배포(`pages.yml`) |

## 시작하기
1. 저장소 **Settings → Pages → Source: GitHub Actions** 로 설정
2. `main`에 push 하면 자동 배포 → `https://내아이디.github.io/저장소이름/`
3. 학습: `pi_colab.ipynb` 를 Colab(GPU)에서 열어 실행
4. 생성된 `models/pi_value.onnx` 를 커밋하면 사이트에 함께 배포됩니다

## 로컬 테스트
```
pip install python-chess numpy
python tests/test_knowledge.py
```

© Lee Seong Jun. 라이선스는 공개 전에 직접 정해 `LICENSE` 파일로 추가하세요.
