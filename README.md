# Introduction to AI — 인공지능 개론

A bilingual (English / 한국어) online course in 7 parts and 53 chapters for complete beginners, published with GitHub Pages:
<https://himmelsscheibevonnebra.github.io/introduction-of-ai/>

영어/한국어 온라인 강의 사이트입니다. 7부 53장으로 되어 있고, 프로그래밍과 수학을 처음 배우는 학생을 기준으로 썼습니다. GitHub Pages로 배포합니다. 강의 노트는 사이트에서 읽고, 예제는 장마다 있는 Colab 노트북(한국어·영어 각각)으로 실행합니다. 페이지 구조와 디자인은 [Python Lab](https://himmelsscheibevonnebra.github.io/python-lab/)을 따릅니다 (브라우저 안 가상 머신은 없음).

## 구성

```text
chapters.json                   목차: 부 → 장 (id, 짧은 이름, 제목, 요약, 주제, 참고 도서)
content/<장 id>/                작성된 장 (meta.json이 있으면 "공개"로 표시)
  meta.json                     학습 목표, 예제 목록, 예제별 "코드 한 줄씩 읽기"(walk)
  notes.en.html, notes.ko.html  강의 노트 (HTML 조각)
  examples/<이름>.py            예제 (영어 주석).  "# %%"로 노트북 셀을 나눔
  examples/<이름>.ko.py         같은 코드, 한국어 주석
  examples/<이름>.out           실행 결과 (scripts/run-examples.py가 만듦)
  examples/*.png                예제가 저장한 그림
  media/story.py                "옛날 이야기" 그림을 그리는 스크립트 (scripts/storyfig.py 사용)
  media/story.ko.png, .en.png   그 그림 (한국어판, 영어판)
notebooks/en/NN-<장 id>.ipynb   영어 Colab 노트북 (scripts/make-notebooks.py가 만듦)
notebooks/ko/NN-<장 id>.ipynb   한국어 Colab 노트북 (.ko.py와 한국어 해설 사용)
index.html, <장 id>/index.html, 404.html   생성된 페이지 (scripts/gen-pages.mjs)
css/style.css, js/lang.js       스타일과 언어 전환 (Python Lab에서 가져와 색만 바꿈)
```

## 장을 추가하거나 고치기

본보기는 `content/vectors/`입니다.

1. 노트(`notes.*.html`)에 쓰는 상자
   - `<div class="prereq">` 시작하기 전에: 필요한 장과 지식
   - `<div class="intuition">` 쉽게 말하면: 번호가 붙은 절마다 맨 앞에
   - `<div class="terms"><dl><dt>용어</dt><dd>풀이</dd></dl></div>` 용어 풀이
   - `<p class="formula">수식</p>` 바로 뒤에 `<p class="read">읽는 법: …</p>`
   - `<div class="key">` 요약, `<div class="exercise">` 연습 문제
   - `<div class="story">` 옛날 이야기: 제목(`<h3>`), 이야기, `<figure class="story-figure"><img src="media/story.ko.png" …>`, 출처(`<p class="story-source">`). 그림은 `media/story.py`로 직접 그리고(사진·그림 복제 금지), `python3 content/<장 id>/media/story.py`로 만듭니다.
   - 다른 장은 `<a data-ch="장 id"></a>`로만 가리킵니다. "N장" 번호는 페이지를 만들 때 채워지므로 장을 나누거나 옮겨도 맞게 바뀝니다.
2. 예제 파일 규칙
   - 첫 주석 블록: 첫 줄은 제목, 나머지는 노트북의 설명 셀이 됩니다.
   - `# %%` 로 셀을 나눕니다. 주석만 있는 셀은 노트북에서 설명(markdown) 셀이 됩니다.
   - `# script-only` 가 붙은 줄은 노트북에서 빠지고, `# notebook-only: 코드` 는 노트북에서 `코드`가 됩니다 (예: `plt.show()`).
   - `<이름>.ko.py`는 주석만 한국어로 바꾼 같은 코드입니다. docstring 대신 주석을 씁니다.
3. `meta.json`의 `walk`: 예제마다 `{"code": "코드 조각", "text": "설명"}` 목록을 en/ko로 둡니다. 코드 조각은 파일에 그대로 있어야 하고 파일 순서를 따라야 합니다. 페이지에서는 코드 아래에, 노트북에서는 그 줄이 있는 셀 바로 뒤에 나옵니다.
4. 검사와 다시 만들기

   ```bash
   python3 scripts/run-examples.py [장 id ...]     # 예제 실행 → .out, 그림
   python3 scripts/check-ko-code.py [장 id ...]    # .ko.py가 주석 말고는 같은지
   python3 scripts/check-chapter.py [장 id ...]    # 노트 구조, 상자, 장 참조, walk, 숫자 확인
   python3 scripts/make-notebooks.py [장 id ...]   # 노트북 (인자 없으면 전체를 새로 만듦)
   python3 scripts/test-notebooks.py [장 id ...]   # 노트북을 처음부터 끝까지 실행
   node scripts/gen-pages.mjs                      # 페이지
   ```

5. 로컬에서 보기: `python3 -m http.server 8000` → <http://localhost:8000>

## 배포

```bash
gh repo create himmelsscheibevonnebra/introduction-of-ai --public --source . --push
gh api -X POST repos/himmelsscheibevonnebra/introduction-of-ai/pages -f "source[branch]=main" -f "source[path]=/"
```

Colab 버튼은 `github.com/himmelsscheibevonnebra/introduction-of-ai`의 `main` 브랜치에 있는 노트북을 엽니다 (`chapters.json`의 `site`에서 바꿀 수 있음). 페이지의 언어에 맞는 노트북(`notebooks/ko/` 또는 `notebooks/en/`)이 열립니다.

## 진행 상황

- 1–7부 53개 장 모두 완성: 초보자용 강의 노트(영어·한국어), 예제 138개(영어 주석·한국어 주석 두 벌), Colab 노트북 106개(한국어 53, 영어 53)
- 신경망 장부터 PyTorch 사용 (Colab에 기본 설치됨). 모든 예제는 인터넷·API 키·모델 다운로드 없이 CPU에서 실행됨
