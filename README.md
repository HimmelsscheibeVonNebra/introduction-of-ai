# Introduction to AI — 인공지능 개론

A bilingual (English / 한국어) online course in 7 parts and 41 chapters, published with GitHub Pages:
<https://himmelsscheibevonnebra.github.io/introduction-of-ai/>

영어/한국어 온라인 강의 사이트입니다. 7부 41장으로 되어 있고, GitHub Pages로 배포합니다. 강의 노트는 사이트에서 읽고, 예제는 장마다 하나씩 있는 Colab 노트북으로 실행합니다. 페이지 구조와 디자인은 [Python Lab](https://himmelsscheibevonnebra.github.io/python-lab/)을 따릅니다 (브라우저 안 가상 머신은 없음).

## 구성

```text
chapters.json                 목차: 부 → 장 (id, 짧은 이름, 제목, 요약, 주제, 참고 도서)
content/<장 id>/              작성된 장만 있음 (meta.json이 있으면 "공개"로 표시)
  meta.json                   학습 목표와 예제 목록
  notes.en.html, notes.ko.html  강의 노트 (HTML 조각)
  examples/*.py               예제 소스.  "# %%"로 노트북 셀을 나눔
  examples/<이름>.out          실행 결과 (scripts/run-examples.py가 만듦)
  examples/*.png              예제가 저장한 그림
notebooks/NN-<장 id>.ipynb     Colab 노트북 (scripts/make-notebooks.py가 만듦)
index.html, <장 id>/index.html, 404.html   생성된 페이지 (scripts/gen-pages.mjs)
css/style.css, js/lang.js     스타일과 언어 전환 (Python Lab에서 가져와 색만 바꿈)
```

## 장을 추가하거나 고치기

1. `content/<장 id>/`에 `meta.json`, `notes.en.html`, `notes.ko.html`, `examples/`를 만듭니다 (기존 장을 본보기로).
2. 예제 파일 규칙
   - 첫 주석 블록: 첫 줄은 제목, 나머지는 노트북의 설명 셀이 됩니다.
   - `# %%` 로 셀을 나눕니다. 주석만 있는 셀은 노트북에서 설명(markdown) 셀이 됩니다.
   - `# script-only` 가 붙은 줄은 노트북에서 빠지고, `# notebook-only: 코드` 는 노트북에서 `코드`가 됩니다 (예: `plt.show()`).
3. 다시 만들기

   ```bash
   python3 scripts/run-examples.py      # 예제 실행 → .out, 그림
   python3 scripts/make-notebooks.py    # 노트북
   node scripts/gen-pages.mjs           # 페이지
   ```

4. 로컬에서 보기: `python3 -m http.server 8000` → <http://localhost:8000>

## 배포

```bash
gh repo create himmelsscheibevonnebra/introduction-of-ai --public --source . --push
gh api -X POST repos/himmelsscheibevonnebra/introduction-of-ai/pages -f "source[branch]=main" -f "source[path]=/"
```

Colab 버튼은 `github.com/himmelsscheibevonnebra/introduction-of-ai`의 `main` 브랜치에 있는 노트북을 엽니다 (`chapters.json`의 `site`에서 바꿀 수 있음).

## 진행 상황

- 1–7부 41개 장 모두 완성: 강의 노트(영어·한국어), 예제 88개, Colab 노트북 41개
- 19장부터 PyTorch 사용 (Colab에 기본 설치됨). 모든 예제는 인터넷·API 키·모델 다운로드 없이 CPU에서 실행됨
