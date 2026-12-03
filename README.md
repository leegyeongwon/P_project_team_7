# P_project_team_7
Team7  

## 팀원들을 위한 안내  
0. git pull origin main
1. docker-compose.yml과 같은 위치에 .env파일 생성하기  
2. .env_example 안의 내용물을 .env에 복사해 넣기 
3. 각자 LLM의 API 키를 발급해서 채워넣기. 없다면 Gemini 하나만 넣어도 작동 합니다. (https://aistudio.google.com/api-keys)
4. docker-compose.yml이 있는 위치에서 'docker compose up' 실행
5. http://localhost:8501 , http://localhost:4000 웹 브라우저에서 접근해 테스트.

컨테이너 기동은 시간이 오래걸릴 수 있습니다.

http://localhost:8501 : streamlit 프론트엔드
http://localhost:4000 : litellm LLM 관리 콘솔 화면. id는 'admin' , 비번은 .env.example 안에 'LITELLM_MASTER_KEY'값을 가져다 쓰시면 됩니다.

실제 서버에 올리거나 서비스 할 때는 각 키값들을 반드시 변경해야합니다. 지금은 테스트라 .env.example에 여러가지 값들을 넣어뒀습니다.



cat >> .env <<EOF

# ================== Langfuse ==================
POSTGRES_PASSWORD="password"
LANGFUSE_SALT="$(openssl rand -base64 32)"
LANGFUSE_NEXTAUTH_SECRET="$(openssl rand -base64 32)"
LANGFUSE_ENCRYPTION_KEY="$(openssl rand -hex 32)"
CLICKHOUSE_PASSWORD="$(openssl rand -hex 16)"
REDIS_AUTH="$(openssl rand -hex 16)"
MINIO_ROOT_PASSWORD="$(openssl rand -hex 16)"
LANGFUSE_PUBLIC_KEY="pk-lf-$(openssl rand -hex 16)"
LANGFUSE_SECRET_KEY="sk-lf-$(openssl rand -hex 16)"
LANGFUSE_USER_EMAIL="admin@example.com"
LANGFUSE_USER_PASSWORD="$(openssl rand -hex 12)"
EOF