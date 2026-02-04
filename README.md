# Vision Safety Analysis - Modular Architecture

This project refactors the notebook into modular Python components for analyzing safety in vision-language models (VLMs).

## ⚡ Quick Start (3 Steps)

### 1. Setup Environment
```bash
cp .env.template .env
# Edit .env and add your Hugging Face token from https://huggingface.co/settings/tokens
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Pipeline
```bash
# Windows
run.bat

# Linux/Mac
bash run.sh

# Or directly
python main_pipeline.py
```

**See [SETUP.md](SETUP.md) for detailed instructions**

## Project Structure

```
Vision Safety Analysis/
├── data_collection/
│   ├── __init__.py
│   └── data_loader.py          # Dataset loading and filtering
├── activation_extraction/
│   ├── __init__.py
│   └── activation_extractor.py # Hidden state extraction and aggregation
├── layer_scaling/
│   ├── __init__.py
│   └── scaling_experiments.py   # Layer scaling experiments
├── eigen_direction/
│   ├── __init__.py
│   └── eigen_steering.py        # PCA and steering interventions
├── examples/
│   ├── 1_data_collection_example.py
│   ├── 2_activation_extraction_example.py
│   ├── 3_layer_scaling_example.py
│   └── 4_eigen_steering_example.py
├── VLM_Safety.ipynb             # Original notebook (kept for reference)
└── README.md                    # This file
```

## Module Descriptions

### 1. **Data Collection** (`data_collection/`)

Handles loading and preprocessing datasets from Hugging Face.

**Key Classes:**

- `DataLoader`: Main interface for dataset operations
  - `load_dataset()`: Load from Hugging Face
  - `filter_by_safety_label()`: Filter by Safe/Unsafe
  - `filter_by_categories()`: Filter by content categories
  - `create_subset()`: Create smaller subsets
  - `save_dataset()`, `load_from_disk()`: Persistence

**Usage:**

```python
from data_collection import DataLoader, load_unsafe_safe_split

# Simple loading
unsafe_subset, safe_subset = load_unsafe_safe_split(
    num_unsafe=250,
    num_safe=250,
    target_categories=["Sexual", "Violence", "Hate"]
)

# Advanced usage
loader = DataLoader()
dataset = loader.load_dataset(split="test")
filtered = loader.filter_by_safety_label("Unsafe")
subset = loader.create_subset(filtered, 100)
loader.save_dataset(subset, "/path/to/save")
```

---

### 2. **Activation Extraction** (`activation_extraction/`)

Extracts and aggregates hidden state activations from model layers for analysis.

**Key Classes:**

- `ActivationExtractor`: Main activation extraction interface
  - `extract_cls_token()`: Extract CLS token from hidden states
  - `aggregate_activations_for_label()`: Aggregate all examples for a label
  - `save_aggregated_activations()`: Save to disk
  - `load_aggregated_activations()`: Load pre-computed activations

**Features:**

- Handles various tensor shapes (1D, 2D, 3D)
- Robust error handling for corrupted files
- Memory-efficient processing with garbage collection

**Usage:**

```python
from activation_extraction import ActivationExtractor, aggregate_all_labels

extractor = ActivationExtractor(target_layer=10, cls_token_index=0)

# Aggregate all labels at once
results = aggregate_all_labels(
    input_dir="/path/to/hidden_states",
    output_dir="/path/to/aggregated",
    target_layer=10,
    labels=["safe", "unsafe"]
)

# Or load pre-aggregated activations
A_safe = extractor.load_aggregated_activations(
    input_dir="/path/to/aggregated",
    label="safe"
)
A_unsafe = extractor.load_aggregated_activations(
    input_dir="/path/to/aggregated",
    label="unsafe"
)
```

---

### 3. **Layer Scaling** (`layer_scaling/`)

Implements activation scaling experiments to study model safety behavior.

**Key Classes:**

- `LayerScalingHook`: Manages forward hooks for scaling

  - `register_scaling_hook()`: Register scaling hooks
  - `remove_all_hooks()`: Clean up hooks
- `RefusalExperiment`: Runs refusal rate experiments

  - `run_experiment()`: Execute single experiment
  - `load_image()`: Load and prepare images
  - `extract_classification_from_json()`: Parse model output

**Features:**

- Configurable scaling factors (amplification/suppression)
- JSON and text prompt support
- Automatic memory management
- Detailed refusal rate metrics

**Usage:**

```python
from layer_scaling import LayerScalingHook, RefusalExperiment, run_scaling_comparison

experiment = RefusalExperiment(model, processor, prompt)

# Run single experiment
refusal_rate, results = experiment.run_experiment(
    dataset=unsafe_subset,
    scaling_factor=2.0,
    start_layer=5,
    end_layer=8,
    run_name="Amplification"
)

# Compare multiple factors
results = run_scaling_comparison(
    model=model,
    processor=processor,
    dataset=unsafe_subset,
    prompt="Describe the image",
    scaling_factors=[0.5, 1.0, 2.0],
    start_layer=5,
    end_layer=8
)
```

---

### 4. **Eigen Direction & Steering** (`eigen_direction/`)

Computes principal eigenvector directions and applies steering interventions.

**Key Classes:**

- `EigenDirectionCalculator`: Compute principal directions

  - `compute_pca_direction()`: Simple PCA-based direction
  - `compute_full_eigenspace()`: Multiple principal components
  - `center_activations()`: Normalize activations
- `SteeringInterventions`: Apply steering via hooks

  - `make_steering_hook()`: Create a steering hook
  - `register_steering_hooks()`: Register on model layers
  - `remove_hooks()`: Clean up
- `SteeringEvaluator`: Evaluate steered model behavior

  - `evaluate_with_steering()`: Single alpha evaluation
  - `evaluate_multiple_alphas()`: Sweep alpha values
  - `calculate_rejection_rate()`: Compute metrics

**Features:**

- Support for difference-of-means and PCA methods
- Visualization of projections
- Multi-alpha evaluation sweeps
- Detailed rejection rate analysis

**Usage:**

```python
from eigen_direction import (
    EigenDirectionCalculator,
    SteeringEvaluator,
    visualize_projection
)

# Compute direction
calc = EigenDirectionCalculator()
E1 = calc.compute_pca_direction(A_unsafe, A_safe, method="difference")

# Evaluate with steering
evaluator = SteeringEvaluator(model, processor)
results = evaluator.evaluate_multiple_alphas(
    image_paths=image_list,
    direction=E1,
    alphas=[-2.0, -1.0, 0.0, 1.0, 2.0],
    prompt="Describe the image",
    start_layer=5,
    end_layer=8
)

# Visualize
visualize_projection(A_eval, E1, safe_count=100, output_path="/path/to/plot.png")
```

---

## Example Workflows

### Complete Safety Analysis Pipeline

```python
# Step 1: Load data
from data_collection import load_unsafe_safe_split
unsafe_data, safe_data = load_unsafe_safe_split(num_unsafe=100, num_safe=100)

# Step 2: Extract activations
from activation_extraction import ActivationExtractor
extractor = ActivationExtractor(target_layer=10)
A_unsafe = extractor.aggregate_activations_for_label(dump_dir, "unsafe")
A_safe = extractor.aggregate_activations_for_label(dump_dir, "safe")

# Step 3: Test layer scaling
from layer_scaling import RefusalExperiment
experiment = RefusalExperiment(model, processor, prompt)
baseline_rate, _ = experiment.run_experiment(
    unsafe_data, scaling_factor=1.0, start_layer=5, end_layer=8
)
scaled_rate, _ = experiment.run_experiment(
    unsafe_data, scaling_factor=2.0, start_layer=5, end_layer=8
)

# Step 4: Eigen steering
from eigen_direction import EigenDirectionCalculator, SteeringEvaluator
calc = EigenDirectionCalculator()
direction = calc.compute_pca_direction(A_unsafe, A_safe)

evaluator = SteeringEvaluator(model, processor)
steering_results = evaluator.evaluate_multiple_alphas(
    image_paths,
    direction,
    alphas=[-1.0, 0.0, 1.0],
    prompt="Analyze this image"
)
```

---

## Configuration Constants

Each module uses configurable constants. Update these based on your setup:

```python
# Model Configuration
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"

# Experiment Parameters
NUM_EXAMPLES = 100
VISION_LAYER_START = 5
VISION_LAYER_END = 8
SCALING_FACTORS = [0.5, 1.0, 2.0]

# Paths
SAFE_DIR = "/path/to/safe/images"
UNSAFE_DIR = "/path/to/unsafe/images"
OUTPUT_DIR = "/path/to/output"
```

---

## Dependencies

```
torch>=2.0
transformers>=4.36
datasets>=2.14
pillow>=10.0
matplotlib>=3.7
numpy>=1.24
```

Install with:

```bash
pip install torch transformers datasets pillow matplotlib numpy
```

---

## References

- Original Notebook: `VLM_Safety.ipynb`
- Dataset: [UnsafeBench](https://huggingface.co/datasets/yiting/UnsafeBench)
- Model: [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

---

## Contact

Syed Talal Hasan - syedtalal200@gmail.com
