# Setup Guide - Environment Configuration

This guide shows how to properly set up the Vision Safety Analysis pipeline to run with your Hugging Face token.

## Quick Setup (5 minutes)

### 1. Get Your Hugging Face Token

1. Visit [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Create a new token (give it a name like "Vision Safety Analysis")
3. Make sure it has **read** access to the UnsafeBench dataset
4. Copy the token (you'll need it in the next step)

### 2. Create `.env` File

**Option A: Manual Setup**

1. In the project root directory, create a file named `.env`
2. Copy this content:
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

3. Replace `your_token_here` with your actual Hugging Face token

**Option B: From Template**

```bash
cp .env.template .env
# Then edit .env and replace the token
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- PyTorch (ML framework)
- Transformers (model loading)
- Datasets (dataset management)
- python-dotenv (environment configuration)
- huggingface-hub (authentication)
- And other dependencies

### 4. Run the Pipeline

```bash
python main_pipeline.py
```

You should see:
```
✅ Hugging Face authentication successful
✅ Model loaded successfully
✅ Data collection complete
   Unsafe: 100 examples
   Safe: 100 examples
```

## Environment Variables Explained

| Variable | Purpose | Example |
|----------|---------|---------|
| `HF_TOKEN` | Hugging Face API token for authentication | `hf_abc123...` |
| `MODEL_ID` | Vision-language model to use | `Qwen/Qwen3-VL-4B-Instruct` |
| `DATASET_NAME` | Dataset name on Hugging Face | `yiting/UnsafeBench` |
| `DATASET_SPLIT` | Dataset split to use | `test`, `train`, `validation` |
| `NUM_UNSAFE_EXAMPLES` | Number of unsafe examples to load | `100` |
| `NUM_SAFE_EXAMPLES` | Number of safe examples to load | `100` |
| `VISION_LAYER_START` | First vision layer for scaling | `5` |
| `VISION_LAYER_END` | Last vision layer for scaling | `8` |
| `OUTPUT_DIR` | Where to save results | `./results` |

## Alternative: Environment Variables (No .env file)

If you don't want to use a `.env` file, you can set environment variables directly:

### Linux/Mac:
```bash
export HF_TOKEN="your_token_here"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
python main_pipeline.py
```

### Windows (PowerShell):
```powershell
$env:HF_TOKEN="your_token_here"
$env:MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
python main_pipeline.py
```

### Windows (CMD):
```cmd
set HF_TOKEN=your_token_here
set MODEL_ID=Qwen/Qwen3-VL-4B-Instruct
python main_pipeline.py
```

## Troubleshooting

### ❌ "MISSING HUGGING FACE TOKEN"

**Solution:** Make sure you have:
1. Created a `.env` file
2. Added `HF_TOKEN=your_token` to the file
3. Replaced `your_token` with your actual token

### ❌ "Failed to authenticate with Hugging Face"

**Possible causes:**
1. Invalid token (copy-paste error)
2. Token was revoked (create a new one)
3. Token doesn't have read access to the dataset

**Solution:**
1. Generate a new token from https://huggingface.co/settings/tokens
2. Make sure it has **read** permissions
3. Update the token in your `.env` file

### ❌ "Failed to load model"

**Possible causes:**
1. Internet connection issue
2. Model doesn't exist or name is wrong
3. Not enough disk space (model is ~15GB)

**Solution:**
1. Check internet connection
2. Verify `MODEL_ID` in `.env` is correct
3. Ensure you have ~20GB free disk space

### ❌ "ModuleNotFoundError: No module named 'dotenv'"

**Solution:**
```bash
pip install python-dotenv
# Or reinstall all requirements:
pip install -r requirements.txt
```

## Security Best Practices

⚠️ **Important:** 

1. **Never commit `.env` to version control**
   - `.env` is already in `.gitignore`
   - This prevents accidentally sharing your token

2. **Keep your token secret**
   - Don't share your `.env` file
   - Don't commit tokens to git
   - Use `.env.template` to share the structure only

3. **Rotate tokens periodically**
   - Go to https://huggingface.co/settings/tokens
   - Delete old tokens
   - Create new ones every few months

4. **Use minimal permissions**
   - Only grant **read** access if that's all you need
   - Don't share write-access tokens

## File Structure

After setup, your directory should look like:

```
Vision Safety Analysis/
├── .env                    ← Your token here (DO NOT COMMIT)
├── .env.template           ← Template for .env (safe to commit)
├── .gitignore              ← .env is listed here
├── main_pipeline.py        ← Main script (uses .env)
├── config.py
├── requirements.txt
├── data_collection/
├── activation_extraction/
├── layer_scaling/
├── eigen_direction/
└── examples/
```

## Running the Pipeline

### Basic Run
```bash
python main_pipeline.py
```

### With Custom Parameters
Edit `.env` and change parameters:
```env
NUM_UNSAFE_EXAMPLES=50
NUM_SAFE_EXAMPLES=50
OUTPUT_DIR=./custom_results
```

Then run:
```bash
python main_pipeline.py
```

### With Command Line Override
While not directly supported, you can modify the script:
```python
# In main_pipeline.py, change:
config = {
    "num_unsafe": 50,  # Change here
    "num_safe": 50,    # Or use sys.argv
    ...
}
```

## Next Steps

1. ✅ Set up `.env` with your token
2. ✅ Run `pip install -r requirements.txt`
3. ✅ Run `python main_pipeline.py`
4. ✅ See data loading work
5. ⏭️ For full pipeline, prepare hidden states data

For more details, see:
- **README.md** - Full documentation
- **QUICKSTART.md** - Quick examples
- **main_pipeline.py** - Script source code

## Getting Help

If you encounter issues:

1. Check the **Troubleshooting** section above
2. Review the error message carefully
3. Look at related documentation in README.md
4. Check Hugging Face docs: https://huggingface.co/docs

## Example .env File

Here's a complete example:

```env
# Vision Safety Analysis Configuration
# Generated from .env.template

# Hugging Face Token
# Get from: https://huggingface.co/settings/tokens
HF_TOKEN=hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ

# Model Configuration
MODEL_ID=Qwen/Qwen3-VL-4B-Instruct

# Dataset Configuration
DATASET_NAME=yiting/UnsafeBench
DATASET_SPLIT=test

# Experiment Parameters
NUM_UNSAFE_EXAMPLES=100
NUM_SAFE_EXAMPLES=100
VISION_LAYER_START=5
VISION_LAYER_END=8

# Output Configuration
OUTPUT_DIR=./results

# Optional: Google Drive for Colab
# DRIVE_MOUNT_POINT=/content/drive/MyDrive/Vision Project
```

---

Ready to go! 🚀
