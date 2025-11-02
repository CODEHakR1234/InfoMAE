#!/bin/bash

# InfoMAE venv 자동 설치 스크립트

set -e  # 오류 발생시 중단

echo "=================================================="
echo "InfoMAE 가상 환경 설치 스크립트 (venv)"
echo "=================================================="

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Python 버전 확인
echo ""
echo "1️⃣  Python 버전 확인..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Python $PYTHON_VERSION 발견"

# Python 3.8 이상 확인
REQUIRED_VERSION="3.8"
if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then 
    echo -e "${RED}❌ Python 3.8 이상이 필요합니다. 현재: $PYTHON_VERSION${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Python 버전 확인 완료${NC}"

# 가상 환경 생성
echo ""
echo "2️⃣  가상 환경 생성 중..."
if [ -d "venv" ]; then
    echo -e "${YELLOW}⚠️  기존 venv 디렉토리 발견${NC}"
    read -p "   삭제하고 새로 생성하시겠습니까? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        echo "   기존 venv 삭제됨"
    else
        echo "   기존 venv 유지"
    fi
fi

if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✅ 가상 환경 생성 완료${NC}"
fi

# 가상 환경 활성화
echo ""
echo "3️⃣  가상 환경 활성화..."
source venv/bin/activate

# pip 업그레이드
echo ""
echo "4️⃣  pip 업그레이드..."
pip install --upgrade pip setuptools wheel -q
echo -e "${GREEN}✅ pip 업그레이드 완료${NC}"

# 의존성 설치
echo ""
echo "5️⃣  의존성 설치 중... (시간이 걸릴 수 있습니다)"
echo ""

# PyTorch 먼저 설치 (CUDA 버전 감지)
echo "   📦 PyTorch 설치 중..."
if command -v nvidia-smi &> /dev/null; then
    echo "   GPU 감지됨. CUDA 버전 확인 중..."
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
    echo "   CUDA $CUDA_VERSION 감지"
    
    if [[ "$CUDA_VERSION" == "11.8" ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 -q
    elif [[ "$CUDA_VERSION" == "12."* ]]; then
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
    else
        pip install torch torchvision torchaudio -q
    fi
else
    echo "   GPU 미감지. CPU 버전 설치..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu -q
fi

# 나머지 의존성
echo "   📦 나머지 패키지 설치 중..."
pip install -r requirements.txt -q

echo -e "${GREEN}✅ 의존성 설치 완료${NC}"

# 설치 검증
echo ""
echo "6️⃣  설치 검증 중..."
python -c "
import sys
import torch
import torchvision
import transformers
import timm

print('✅ PyTorch:', torch.__version__)
print('✅ Transformers:', transformers.__version__)
print('✅ timm:', timm.__version__)
print('✅ CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('✅ CUDA version:', torch.version.cuda)
    print('✅ GPU:', torch.cuda.get_device_name(0))
else:
    print('ℹ️  CPU mode')
" || {
    echo -e "${RED}❌ 검증 실패${NC}"
    exit 1
}

echo -e "${GREEN}✅ 검증 완료${NC}"

# 환경 활성화 메시지
echo ""
echo "=================================================="
echo -e "${GREEN}🎉 설치 완료!${NC}"
echo "=================================================="
echo ""
echo "가상 환경을 사용하려면 다음 명령어를 실행하세요:"
echo ""
echo -e "${YELLOW}  source venv/bin/activate${NC}"
echo ""
echo "비활성화하려면:"
echo ""
echo -e "${YELLOW}  deactivate${NC}"
echo ""
echo "다음 단계:"
echo "  1. 가상 환경 활성화"
echo "  2. python train.py --debug (테스트 실행)"
echo "  3. QUICKSTART.md 참조"
echo ""
echo "=================================================="

