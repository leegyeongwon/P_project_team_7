# P_project_team_7
Team7  

## 팀원들을 위한 안내  
git pull origin main
docker-compose.yml과 같은 위치에 .env파일 생성하기
.env_example 안의 내용물을 .env에 복사해 넣기
각자 LLM의 API 키를 발급해서 채워넣기. 없다면 Gemini 하나만 넣어도 작동 합니다. (https://aistudio.google.com/api-keys)
docker-compose.yml이 있는 위치에서 'docker compose up' 실행
http://localhost:8501 , http://localhost:4000 , http://localhost:3000 웹 브라우저에서 접근해 테스트.
컨테이너 기동은 시간이 오래걸릴 수 있습니다.

http://localhost:8501 : streamlit 프론트엔드
http://localhost:4000 : litellm LLM 관리 콘솔 화면. id는 'admin' , 비번은 .env.example 안에 'LITELLM_MASTER_KEY'값을 가져다 쓰시면 됩니다.
http://localhost:3000 : langfuse 콘솔화면. id는 'admin@example.com', 비번은 .env.example 안에 'LANGFUSE_USER_PASSWORD'

실제 서버에 올리거나 서비스 할 때는 각 키값들을 반드시 변경해야합니다. 지금은 테스트라 .env.example에 여러가지 값들을 넣어뒀습니다.


## Langfuse 프롬프트 관리를 위한 선행 과정
작품 적재·분석과 평가 실행 방법, 환경 변수는 모듈 README에 정리되어 있습니다.

    docker compose up
    docker exec -it novel_fastapi_backend bash
    cd /app

    ... Langfuse가 켜지기를 기다림 http://localhost:3000 접속가능 해지면...

    python -m novel_graph.seed_prompts

  업데이트: 이제 컨테이너 실행 시 자동으로 실행 됩니다.

  docker compose up --build


## LangGraph 질의응답·분석 파이프라인 (backend/novel_graph)
소설의 문체·내용·서사 유사도 추천, 조건 검색, 원문 근거 질의응답을 처리합니다. 자세한 사용법은 [backend/novel_graph/README.md](backend/novel_graph/README.md)를 보세요.

1. `.env`에 Gemini 키 하나만 있으면 동작합니다. OpenAI·Anthropic 키가 있으면 추가로 넣을 수 있고, 기본 모델의 키가 없으면 키가 있는 모델로 자동 전환됩니다. (Anthropic은 임베딩 모델이 없어 채팅에만 사용됩니다.)
2. `docker compose up -d --build backend` 로 백엔드를 실행합니다.
3. http://localhost:8000/docs 에서 `POST /graph/ask`를 테스트합니다.

```bash
curl -s localhost:8000/graph/ask -H "Content-Type: application/json" \
  -d '{"query": "Frankenstein과 비슷한 작품 추천해줘"}'
```