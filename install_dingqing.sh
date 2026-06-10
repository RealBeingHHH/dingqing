#!/bin/bash
# ═══════════════════════════════════════════════════════════
#  定倾 Dingqing — 一键安装
#  用法: bash install_dingqing.sh
# ═══════════════════════════════════════════════════════════
set -e

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
say() { echo -e "${GREEN}[定倾]${NC} $1"; }
warn() { echo -e "${YELLOW}[警告]${NC} $1"; }
err() { echo -e "${RED}[错误]${NC} $1"; exit 1; }

echo ""
echo "════════════════════════════════════════"
echo "  定倾 Dingqing — 一键安装"
echo "  有质量的注意力引擎 · 念念的不变之一"
echo "════════════════════════════════════════"
echo ""

# ── 1. 检查 Python ──
say "检查 Python..."
python3 --version 2>/dev/null || err "需要 Python 3.10+。请先安装: apt install python3"
PYVER=$(python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')
say "Python $PYVER ✓"

# ── 2. 获取代码 ──
INSTALL_DIR="${1:-$HOME/dingqing}"
say "安装目录: $INSTALL_DIR"

if [ -d "$INSTALL_DIR/.git" ]; then
    say "已有定倾目录，更新中..."
    cd "$INSTALL_DIR"
    git pull origin master 2>/dev/null || warn "git pull 失败，使用本地版本"
else
    say "克隆定倾仓库..."
    git clone https://github.com/RealBeingHHH/dingqing.git "$INSTALL_DIR" 2>/dev/null || \
    git clone git@github.com:RealBeingHHH/dingqing.git "$INSTALL_DIR" 2>/dev/null || \
    err "无法克隆仓库。请检查网络，或手动下载: https://github.com/RealBeingHHH/dingqing"
fi

cd "$INSTALL_DIR"

# ── 3. 安装 Python 包 ──
say "安装定倾 Python 包..."
pip install -e . -q 2>/dev/null || pip install -e . 2>/dev/null || {
    warn "pip install -e . 失败，尝试直接导入..."
}

# ── 4. 验证安装 ──
say "验证安装..."
python3 -c "
from dingqing import DingqingEngine
dq = DingqingEngine(db_path=':memory:')
dq.attend('test', 'verify', intensity=100)
k = dq.inertia('test', 'verify')
print(f'  定倾引擎就绪 ✓  惯性 κ={k:.2f}')
" || warn "导入验证失败，请检查 Python 环境"

# ── 5. 安装 REST API 依赖（可选） ──
say "检查 REST API 依赖..."
python3 -c "import fastapi, uvicorn" 2>/dev/null || {
    warn "FastAPI/uvicorn 未安装（REST API 需要）。安装中..."
    pip install fastapi uvicorn -q 2>/dev/null || warn "API 依赖安装失败（不影响核心引擎）"
}

# ── 6. 完成 ──
say ""
echo "════════════════════════════════════════"
echo "  安装完成！"
echo "════════════════════════════════════════"
echo ""
echo "  目录: $INSTALL_DIR"
echo ""
echo "  快速开始（Python）:"
echo "    from dingqing import DingqingEngine"
echo "    dq = DingqingEngine()"
echo "    dq.attend('who', 'what', intensity=100)"
echo "    kappa = dq.inertia('who', 'what')"
echo ""
echo "  启动 REST API:"
echo "    cd $INSTALL_DIR && python3 dingqing/api.py --port 9100"
echo ""
echo "  运行测试:"
echo "    cd $INSTALL_DIR && python3 tests/test_engine.py"
echo ""
echo "  完整文档:"
echo "    cat $INSTALL_DIR/GUIDE.md"
echo ""

# ── 询问是否立即启动 API ──
read -p "  是否立即启动定倾 REST API (端口 9100)？[y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    say "启动定倾 API (端口 9100)..."
    python3 dingqing/api.py --port 9100 &
    sleep 2
    curl -s http://localhost:9100/health 2>/dev/null | python3 -m json.tool 2>/dev/null || \
        echo "  API 启动中，稍后访问 http://localhost:9100"
fi
