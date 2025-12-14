#!/bin/bash
set -e

echo "🚀 5D Interpolator - Quick Start"
echo "=================================="

# Check location
[[ -d "backend" && -d "frontend" ]] || { echo "❌ Run from interpolator/ directory"; exit 1; }

# Check ports
for port in 8000 3000; do
  if ss -ltn | grep -q ":$port "; then
    echo "❌ Port $port already in use. Stop existing processes first:"
    echo "   pkill -f 'uvicorn main:app|next dev'"
    exit 1
  fi
done

echo "✅ Ports available"
echo ""

# Start backend
echo "📦 Starting backend..."
cd backend
[[ -d venv ]] || python3 -m venv venv
source venv/bin/activate
pip install -q -e .
uvicorn main:app --reload --host 0.0.0.0 --port 8000 > backend.log 2>&1 &
cd ..

# Start frontend
echo "🎨 Starting frontend..."
cd frontend
[[ -d node_modules ]] || npm install --silent
HOST=0.0.0.0 PORT=3000 npm run dev > frontend.log 2>&1 &
cd ..

# Wait for services (check if ports are listening)
echo "⏳ Waiting for services..."
BACKEND_UP=0
FRONTEND_UP=0
for i in {1..30}; do
  # Check if ports are listening (doesn't require root)
  ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]' && BACKEND_UP=1
  ss -ltn 2>/dev/null | grep -qE ':3000[[:space:]]' && FRONTEND_UP=1
  [[ $BACKEND_UP -eq 1 && $FRONTEND_UP -eq 1 ]] && break
  sleep 0.5
done

if [[ $BACKEND_UP -eq 0 || $FRONTEND_UP -eq 0 ]]; then
  echo "❌ Services failed to start. Check logs:"
  echo "   tail backend/backend.log frontend/frontend.log"
  exit 1
fi


echo ""
echo "✅ Application running!"
echo "=================================="
echo "📍 Frontend:  http://localhost:3000"
echo "📍 Backend:   http://localhost:8000"
echo "📍 API Docs:  http://localhost:8000/docs"
echo ""
echo "📝 Logs: backend/backend.log, frontend/frontend.log"
echo ""
echo "🛑 To stop:"
echo "   pkill -f 'uvicorn main:app|next dev'"
echo ""