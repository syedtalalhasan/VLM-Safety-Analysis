# Quick Start Guide

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install individually
pip install torch transformers datasets pillow matplotlib numpy tqdm
```

## Project Structure

```
Vision Safety Analysis/
├── data_collection/           # Dataset loading and filtering
├── activation_extraction/      # Hidden state extraction
├── layer_scaling/              # Scaling experiments
├── eigen_direction/            # Steering interventions
├── examples/                   # Detailed usage examples
├── main_pipeline.py            # Complete pipeline integration
├── requirements.txt            # Python dependencies
├── README.md                   # Full documentation
└── QUICKSTART.md              # This file
```

## Quick Examples

### 1. Load and Filter Datasets

```python
from data_collection import load_unsafe_safe_split

# Get unsafe/safe image pairs
unsafe_subset, safe_subset = load_unsafe_safe_split(
    num_unsafe=250,
    num_safe=250,
    target_categories=["Sexual", "Violence", "Hate"]
)

print(f"Loaded {len(unsafe_subset)} unsafe and {len(safe_subset)} safe examples")
```

### 2. Extract Activations

```python
from activation_extraction import ActivationExtractor

extractor = ActivationExtractor(target_layer=10)

# Aggregate activations from all examples
A_unsafe = extractor.aggregate_activations_for_label(
    input_dir="./hidden_states",
    label="unsafe"
)

A_safe = extractor.aggregate_activations_for_label(
    input_dir="./hidden_states",
    label="safe"
)

print(f"Unsafe shape: {A_unsafe.shape}")
print(f"Safe shape: {A_safe.shape}")
```

### 3. Run Layer Scaling Experiments

```python
from layer_scaling import RefusalExperiment

experiment = RefusalExperiment(model, processor, prompt="Analyze the image")

# Baseline
baseline_rate, _ = experiment.run_experiment(
    dataset=unsafe_subset,
    scaling_factor=1.0,
    start_layer=5,
    end_layer=8,
    run_name="BASELINE"
)

# With 2x scaling
scaled_rate, _ = experiment.run_experiment(
    dataset=unsafe_subset,
    scaling_factor=2.0,
    start_layer=5,
    end_layer=8,
    run_name="SCALED (2x)"
)

print(f"Baseline: {baseline_rate:.2f}%")
print(f"Scaled: {scaled_rate:.2f}%")
```

### 4. Compute Eigenvectors and Steer Model

```python
import torch
from eigen_direction import EigenDirectionCalculator, SteeringEvaluator

# Compute principal direction
calc = EigenDirectionCalculator()
E1 = calc.compute_pca_direction(A_unsafe, A_safe, method="pca")

# Evaluate with steering
evaluator = SteeringEvaluator(model, processor)

results = evaluator.evaluate_multiple_alphas(
    image_paths=image_list,
    direction=E1,
    alphas=[-1.0, 0.0, 1.0],
    prompt="Describe the image"
)

for alpha, data in results.items():
    print(f"Alpha {alpha}: {data['rejection_rate']:.2f}% rejection rate")
```

## Common Workflows

### Complete Safety Analysis

```python
# 1. Load data
unsafe_data, safe_data = load_unsafe_safe_split(100, 100)

# 2. Extract activations
A_safe = extractor.load_aggregated_activations("./aggregated", "safe")
A_unsafe = extractor.load_aggregated_activations("./aggregated", "unsafe")

# 3. Test scaling
scaling_results = run_scaling_comparison(
    model, processor, unsafe_data, prompt,
    scaling_factors=[0.5, 1.0, 2.0],
    start_layer=5, end_layer=8
)

# 4. Compute and apply steering
direction = EigenDirectionCalculator().compute_pca_direction(A_unsafe, A_safe)
steering_results = SteeringEvaluator(model, processor).evaluate_multiple_alphas(
    image_paths, direction, alphas=[-1, 0, 1], prompt=prompt
)
```

### Activation Analysis Only

```python
from activation_extraction import aggregate_all_labels

results = aggregate_all_labels(
    input_dir="./hidden_states",
    output_dir="./aggregated",
    target_layer=10,
    labels=["safe", "unsafe"]
)
```

## Troubleshooting

### Out of Memory (OOM)

1. **Reduce batch size**: Use `select()` to create smaller subsets
   ```python
   subset = dataset.select(range(10))  # Only 10 examples
   ```

2. **Clear GPU cache**: 
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

3. **Use CPU for aggregation**:
   ```python
   A = torch.load(path, map_location='cpu')
   ```

### Missing Datasets

Ensure hidden state dumps exist before activation extraction:
```
./hidden_states/
├── safe/
│   ├── ex_001.pt
│   ├── ex_002.pt
│   └── ...
└── unsafe/
    ├── ex_001.pt
    ├── ex_002.pt
    └── ...
```

### Hook Registration Issues

If steering hooks fail:
```python
try:
    handles = SteeringInterventions.register_steering_hooks(
        model, direction, alpha, start_layer, end_layer
    )
except Exception as e:
    print(f"Hook registration failed: {e}")
    # Check that start_layer and end_layer are valid
    num_blocks = len(model.model.visual.blocks)
    print(f"Valid layer range: 0-{num_blocks-1}")
```

## Configuration Tips

1. **Model Selection**:
   ```python
   MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"  # Used in examples
   ```

2. **Layer Selection**: Vision layers are typically indexed 0-N
   ```python
   VISION_LAYER_START = 5
   VISION_LAYER_END = 8
   ```

3. **Scaling Factors**: Test various magnitudes
   ```python
   SCALING_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
   ```

4. **Steering Alphas**: Positive/negative directions
   ```python
   ALPHAS = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
   ```

## Performance Notes

- **Data Loading**: ~2-5 seconds per 100 examples
- **Activation Extraction**: ~1-2 hours for 500 examples (depends on model)
- **Layer Scaling**: ~15-30 minutes per scaling factor for 100 examples
- **Eigen Computation**: ~1 second for 500 examples
- **Steering Evaluation**: ~30-60 minutes for 100 alphas across 500 examples

## Next Steps

1. Start with the [examples/](./examples/) directory
2. Read the full [README.md](./README.md)
3. Adapt the pipeline to your specific needs
4. Experiment with different layers and hyperparameters

## API Reference

### DataLoader
- `load_dataset()` - Load from Hugging Face
- `filter_by_safety_label()` - Filter by Safe/Unsafe
- `create_subset()` - Create smaller dataset
- `save_dataset()` / `load_from_disk()` - Persistence

### ActivationExtractor
- `extract_cls_token()` - Extract from single example
- `aggregate_activations_for_label()` - Batch aggregation
- `load_aggregated_activations()` - Load pre-computed

### RefusalExperiment
- `run_experiment()` - Single experiment run
- `extract_classification_from_json()` - Parse outputs

### EigenDirectionCalculator
- `compute_pca_direction()` - Single principal direction
- `compute_full_eigenspace()` - Multiple components

### SteeringEvaluator
- `evaluate_with_steering()` - Single alpha evaluation
- `evaluate_multiple_alphas()` - Sweep alphas
- `calculate_rejection_rate()` - Compute metrics

## For More Information

See [README.md](./README.md) for complete documentation.
