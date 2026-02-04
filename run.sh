#!/bin/bash
# Vision Safety Analysis - Quick Run Script
# This script sets up the environment and runs the pipeline

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║      Vision Safety Analysis - Pipeline Launcher            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "❌ ERROR: .env file not found!"
    echo ""
    echo "Please create .env file:"
    echo "  1. Copy: cp .env.template .env"
    echo "  2. Edit: nano .env  (or your preferred editor)"
    echo "  3. Add your Hugging Face token"
    echo "  4. Save and try again"
    echo ""
    echo "See SETUP.md for detailed instructions."
    exit 1
fi

echo "✅ .env file found"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ ERROR: Python not found!"
    echo ""
    echo "Please install Python:"
    echo "  macOS:  brew install python3"
    echo "  Ubuntu: sudo apt-get install python3"
    echo "  Other:  https://www.python.org/"
    exit 1
fi

echo "✅ Python found"
echo ""

# Check if requirements are installed
python3 -c "import dotenv" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "ℹ️ Installing required packages..."
    pip install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "❌ Failed to install requirements"
        exit 1
    fi
    echo ""
fi

echo "✅ Dependencies ready"
echo ""

# Load environment from .env
set -a
source .env
set +a

# Run the main pipeline
echo "🚀 Starting pipeline..."
echo ""

python3 main_pipeline.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Pipeline encountered an error."
    exit 1
fi

echo ""
echo "✅ Pipeline completed successfully!"
