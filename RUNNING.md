# Running the Pipeline - Complete Guide

This document explains how to run the Vision Safety Analysis pipeline with environment variable configuration.

## Prerequisites

- Python 3.8+ installed
- ~20 GB free disk space (for model)
- Hugging Face account and API token
- Internet connection

## Files You Need

```
Vision Safety Analysis/
├── .env                  ← CREATE THIS (with your token)
├── .env.template         ← Template to copy from
├── .env.example          ← Example with comments
├── main_pipeline.py      ← Main script
├── run.bat              ← Windows launcher
├── run.sh               ← Linux/Mac launcher
└── requirements.txt     ← Dependencies
```

## Method 1: Using Launcher Scripts (Easiest)

### Windows

```bash
# Double-click run.bat from File Explorer
# Or run from command line:
run.bat
```

The script will:
1. Check if `.env` exists
2. Check if Python is installed
3. Install dependencies if needed
4. Run the pipeline

### Linux/Mac

```bash
# Give script execute permission (first time only)
chmod +x run.sh

# Run the script
./run.sh
```

## Method 2: Manual Execution

### Step 1: Create `.env` File

**Option A: Copy template**
```bash
cp .env.template .env
```

**Option B: Create manually**

Create a file named `.env` with:
```env
HF_TOKEN=your_token_here
MODEL_ID=Qwen/Qwen3-VL-4B-Instruct
DATASET_NAME=yiting/UnsafeBench
DATASET_SPLIT=test
NUM_UNSAFE_EXAMPLES=100
NUM_SAFE_EXAMPLES=100
VISION_LAYER_START=5
VISION_LAYER_END=8
OUTPUT_DIR=./results
```

Replace `your_token_here` with your actual token from https://huggingface.co/settings/tokens

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run Pipeline

```bash
python main_pipeline.py
```

## Method 3: Command Line Environment Variables

### Windows (PowerShell)

```powershell
$env:HF_TOKEN = "your_token_here"
$env:MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
python main_pipeline.py
```

### Windows (Command Prompt)

```cmd
set HF_TOKEN=your_token_here
set MODEL_ID=Qwen/Qwen3-VL-4B-Instruct
python main_pipeline.py
```

### Linux/Mac

```bash
export HF_TOKEN="your_token_here"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
python main_pipeline.py
```

## Expected Output

When running successfully, you should see:

```
╔════════════════════════════════════════════════════════════╗
🚀 VISION SAFETY ANALYSIS - COMPLETE PIPELINE
╚════════════════════════════════════════════════════════════╝

[1/5] Checking environment...
✅ Hugging Face authentication successful

[2/5] Loading configuration...
✅ Configuration loaded:
   Model: Qwen/Qwen3-VL-4B-Instruct
   Dataset: yiting/UnsafeBench (test)
   Samples: 100 unsafe, 100 safe
   Layers: 5-8

[3/5] Loading model...
📦 Loading model: Qwen/Qwen3-VL-4B-Instruct
✅ Model loaded successfully

[4/5] Initializing pipeline...
✅ Pipeline initialized
   Model: Qwen/Qwen3-VL-4B-Instruct
   Output: ./results

[5/5] Running pipeline stages...

STAGE 1: DATA COLLECTION
✅ Data collection complete
   Unsafe: 100 examples
   Safe: 100 examples

NEXT STEPS
Stage 2 (Activation Extraction) requires pre-extracted hidden states...
```

## Configuration

All settings are in `.env`:

| Variable | Default | Meaning |
|----------|---------|---------|
| `HF_TOKEN` | *required* | Hugging Face API token |
| `MODEL_ID` | `Qwen/Qwen3-VL-4B-Instruct` | Model to load |
| `DATASET_NAME` | `yiting/UnsafeBench` | Dataset name |
| `DATASET_SPLIT` | `test` | Dataset split |
| `NUM_UNSAFE_EXAMPLES` | `100` | Unsafe samples |
| `NUM_SAFE_EXAMPLES` | `100` | Safe samples |
| `VISION_LAYER_START` | `5` | First scaling layer |
| `VISION_LAYER_END` | `8` | Last scaling layer |
| `OUTPUT_DIR` | `./results` | Output directory |

Edit `.env` to customize:

```env
# Use fewer examples for testing
NUM_UNSAFE_EXAMPLES=10
NUM_SAFE_EXAMPLES=10

# Use more layers
VISION_LAYER_START=3
VISION_LAYER_END=10

# Custom output location
OUTPUT_DIR=./my_results
```

## Troubleshooting

### ❌ ".env file not found"

**Problem:** The script can't find your `.env` file

**Solution:**
1. Make sure `.env` exists in the same directory as `main_pipeline.py`
2. Check filename (lowercase `.env`, not `.ENV`)
3. Don't open the file with Windows Notepad (causes encoding issues)

```bash
# Verify the file exists
ls -la .env           # Linux/Mac
dir .env              # Windows
```

### ❌ "MISSING HUGGING FACE TOKEN"

**Problem:** HF_TOKEN is not set in `.env`

**Solution:**
1. Open `.env` in a text editor (VSCode, Sublime, etc.)
2. Replace `your_huggingface_token_here` with your actual token
3. Save the file
4. Run again

```env
# ❌ Wrong
HF_TOKEN=your_huggingface_token_here

# ✅ Correct
HF_TOKEN=hf_AbC123XyZ...
```

### ❌ "Failed to authenticate with Hugging Face"

**Problem:** Token is invalid or was revoked

**Solution:**
1. Generate new token: https://huggingface.co/settings/tokens
2. Make sure it has **read** access
3. Copy entire token (including `hf_` prefix)
4. Update `.env`

### ❌ "ModuleNotFoundError"

**Problem:** Dependencies not installed

**Solution:**
```bash
pip install -r requirements.txt

# Or specific package
pip install python-dotenv
pip install transformers
pip install torch
```

### ❌ "Failed to load model"

**Problem:** Model can't be downloaded (network, space, etc.)

**Solution:**
1. Check internet connection
2. Verify you have ~20 GB free space: `df -h` (Linux/Mac) or `dir C:` (Windows)
3. Check model name in `.env` is correct
4. Try again (may timeout on first attempt)

### ❌ "No module named 'transformers'"

**Problem:** transformers not installed

**Solution:**
```bash
pip install transformers
# Or reinstall everything:
pip install -r requirements.txt
```

## What Happens in the Pipeline

### Stage 1: Data Collection ✅ (Works)
- Loads UnsafeBench dataset from Hugging Face
- Filters into safe/unsafe categories
- Creates specified number of examples
- Results saved to `./results`

### Stage 2-4: (Requires Hidden States)
To continue with stages 2-4, you need:
1. Model inference to extract hidden states
2. Aggregated activation matrices
3. Pre-extracted eigenvectors

See README.md sections 2-4 for details on these stages.

## Advanced Usage

### Use Different Model

Edit `.env`:
```env
MODEL_ID=llava-hf/llava-1.5-7b-hf
```

### Use Different Dataset

```env
DATASET_NAME=another/dataset
DATASET_SPLIT=train
```

### Custom Layers

```env
VISION_LAYER_START=3
VISION_LAYER_END=12
```

### Save Results Elsewhere

```env
OUTPUT_DIR=/path/to/results
```

## Next Steps

1. ✅ Run main pipeline with `python main_pipeline.py`
2. ⏭️ Prepare hidden state data for Stage 2
3. ⏭️ Run activation extraction (Stage 2)
4. ⏭️ Run layer scaling experiments (Stage 3)
5. ⏭️ Run eigen steering analysis (Stage 4)

See [README.md](README.md) for full module documentation.

## Getting Help

- **Setup issues?** → See [SETUP.md](SETUP.md)
- **Code questions?** → See [README.md](README.md)
- **Example code?** → See `examples/` directory
- **Configuration?** → Edit `.env` file

## Security Reminder

⚠️ **Important:**

- `.env` file contains your API token
- Never commit `.env` to version control
- It's already in `.gitignore`
- Share only `.env.template` with others

---

Ready to analyze model safety! 🚀
