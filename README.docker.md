# 🐳 CosyVoice3 Docker 사용 가이드

## 📋 사전 요구사항

### 1. Docker 설치
```bash
# Docker 설치 확인
docker --version
docker compose version
```

### 2. NVIDIA Docker 설치 (GPU 사용 시 필수)
```bash
# NVIDIA Docker 런타임 설치
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# 테스트
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

---

## 🚀 빠른 시작

### 1️⃣ 이미지 빌드 및 실행 (한 번에)
```bash
docker compose up --build
```

### 2️⃣ 백그라운드 실행
```bash
docker compose up -d --build
```

### 3️⃣ 로그 확인
```bash
docker compose logs -f
```

### 4️⃣ 접속
브라우저에서 http://localhost:50000 열기

### 5️⃣ 중지
```bash
docker compose down
```

---

## 📝 주요 명령어

### 컨테이너 관리
```bash
# 빌드만 (실행 안함)
docker compose build

# 시작 (이미 빌드된 경우)
docker compose up

# 시작 (빌드 + 실행)
docker compose up --build

# 백그라운드 실행
docker compose up -d

# 중지 (컨테이너 유지)
docker compose stop

# 중지 + 컨테이너 삭제
docker compose down

# 중지 + 컨테이너 + 볼륨 삭제
docker compose down -v

# 재시작
docker compose restart
```

### 로그 확인
```bash
# 전체 로그
docker compose logs

# 실시간 로그
docker compose logs -f

# 마지막 100줄
docker compose logs --tail=100
```

### 컨테이너 접속
```bash
# Bash 쉘로 접속
docker compose exec cosyvoice bash

# Python 실행
docker compose exec cosyvoice python

# 명령어 실행
docker compose exec cosyvoice python example.py
```

---

## ⚙️ 설정 변경

### 포트 변경
`docker-compose.yml` 파일에서 수정:
```yaml
ports:
  - "8080:50000"  # 8080 포트로 접속
```

### GPU 선택
```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0,1  # GPU 0, 1번 사용
```

### 메모리 제한
```yaml
deploy:
  resources:
    limits:
      memory: 16G
```

---

## 🔧 문제 해결

### 1. GPU 인식 안됨
```bash
# NVIDIA Docker 확인
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# docker-compose.yml에서 GPU 설정 확인
```

### 2. 포트 충돌
```bash
# 다른 포트로 변경
ports:
  - "8080:50000"
```

### 3. 모델 로딩 실패
```bash
# pretrained_models 폴더 확인
ls -la pretrained_models/Fun-CosyVoice3-0.5B/

# 권한 확인
chmod -R 755 pretrained_models/
```

### 4. 메모리 부족
```bash
# docker-compose.yml에 메모리 제한 추가
deploy:
  resources:
    limits:
      memory: 16G
```

### 5. 빌드 실패
```bash
# 캐시 무시하고 재빌드
docker compose build --no-cache

# 이전 이미지 삭제 후 재빌드
docker compose down --rmi all
docker compose up --build
```

---

## 📊 모니터링

### 컨테이너 상태
```bash
# 실행 중인 컨테이너
docker compose ps

# 리소스 사용량
docker stats cosyvoice-server
```

### 헬스체크
```bash
# 헬스체크 상태 확인
docker inspect --format='{{.State.Health.Status}}' cosyvoice-server
```

---

## 🔄 개발 모드

소스 코드 수정 시 자동 반영됩니다 (볼륨 마운트):
- `demo_server.py`
- `demo_static/`
- `cosyvoice/`

단, Python 패키지 변경 시 재빌드 필요:
```bash
docker compose down
docker compose up --build
```

---

## 📦 프로덕션 배포

### 1. 이미지 저장
```bash
docker save cosyvoice:latest | gzip > cosyvoice.tar.gz
```

### 2. 이미지 로드
```bash
docker load < cosyvoice.tar.gz
```

### 3. Docker Hub 푸시 (선택)
```bash
docker tag cosyvoice:latest username/cosyvoice:latest
docker push username/cosyvoice:latest
```

---

## 🛡️ 보안 팁

1. **비root 사용자 실행** (Dockerfile 수정)
```dockerfile
RUN useradd -m -u 1000 cosyvoice
USER cosyvoice
```

2. **읽기 전용 볼륨**
```yaml
volumes:
  - ./pretrained_models:/workspace/CosyVoice/pretrained_models:ro
```

3. **네트워크 격리**
```yaml
networks:
  - cosyvoice-network
```

---

## 📞 지원

문제가 발생하면:
1. 로그 확인: `docker compose logs -f`
2. 컨테이너 상태: `docker compose ps`
3. 헬스체크: `docker inspect cosyvoice-server`

