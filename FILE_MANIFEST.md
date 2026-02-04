"""
FILE MANIFEST - Vision Safety Analysis Refactoring

This document lists all files created during the notebook refactoring.
Generated: 2024
"""

# ==============================================================================
# PROJECT STRUCTURE
# ==============================================================================

PROJECT_ROOT = "Vision Safety Analysis"
"""
Vision Safety Analysis/
├── data_collection/
│   ├── __init__.py                          # Module initialization
│   └── data_loader.py                       # Dataset loading/filtering
│
├── activation_extraction/
│   ├── __init__.py                          # Module initialization
│   └── activation_extractor.py              # Activation extraction/aggregation
│
├── layer_scaling/
│   ├── __init__.py                          # Module initialization
│   └── scaling_experiments.py               # Scaling experiments
│
├── eigen_direction/
│   ├── __init__.py                          # Module initialization
│   └── eigen_steering.py                    # Eigen computation & steering
│
├── examples/
│   ├── 1_data_collection_example.py         # Data collection examples
│   ├── 2_activation_extraction_example.py   # Activation examples
│   ├── 3_layer_scaling_example.py           # Scaling examples
│   └── 4_eigen_steering_example.py          # Steering examples
│
├── VLM_Safety.ipynb                         # Original notebook (reference)
├── __init__.py                              # Project initialization
├── main_pipeline.py                         # Complete pipeline integration
├── config.py                                # Configuration settings
├── requirements.txt                         # Python dependencies
├── README.md                                # Full documentation
├── QUICKSTART.md                            # Quick start guide
├── REFACTORING_SUMMARY.md                   # Refactoring summary
└── FILE_MANIFEST.md                         # This file
"""


# ==============================================================================
# FILE DESCRIPTIONS
# ==============================================================================

FILES = {
    # Core Module Files
    "data_collection/__init__.py": {
        "type": "Module Init",
        "lines": 10,
        "purpose": "Export public API for data_collection module",
        "imports": ["DataLoader", "load_unsafe_safe_split"],
    },
    "data_collection/data_loader.py": {
        "type": "Module Core",
        "lines": 207,
        "purpose": "Load and filter datasets from Hugging Face",
        "classes": ["DataLoader"],
        "functions": ["load_unsafe_safe_split"],
        "key_methods": [
            "load_dataset()",
            "filter_by_safety_label()",
            "filter_by_categories()",
            "create_subset()",
            "save_dataset()",
            "load_from_disk()",
        ],
    },
    
    "activation_extraction/__init__.py": {
        "type": "Module Init",
        "lines": 10,
        "purpose": "Export public API for activation_extraction module",
        "imports": ["ActivationExtractor", "aggregate_all_labels"],
    },
    "activation_extraction/activation_extractor.py": {
        "type": "Module Core",
        "lines": 242,
        "purpose": "Extract and aggregate hidden state activations",
        "classes": ["ActivationExtractor"],
        "functions": ["aggregate_all_labels"],
        "key_methods": [
            "extract_cls_token()",
            "aggregate_activations_for_label()",
            "save_aggregated_activations()",
            "load_aggregated_activations()",
        ],
    },
    
    "layer_scaling/__init__.py": {
        "type": "Module Init",
        "lines": 12,
        "purpose": "Export public API for layer_scaling module",
        "imports": ["LayerScalingHook", "RefusalExperiment", "run_scaling_comparison"],
    },
    "layer_scaling/scaling_experiments.py": {
        "type": "Module Core",
        "lines": 268,
        "purpose": "Run layer scaling experiments on safety",
        "classes": ["LayerScalingHook", "RefusalExperiment"],
        "functions": ["run_scaling_comparison"],
        "key_methods": [
            "register_scaling_hook()",
            "remove_all_hooks()",
            "load_image()",
            "extract_classification_from_json()",
            "run_experiment()",
        ],
    },
    
    "eigen_direction/__init__.py": {
        "type": "Module Init",
        "lines": 12,
        "purpose": "Export public API for eigen_direction module",
        "imports": [
            "EigenDirectionCalculator",
            "SteeringInterventions",
            "SteeringEvaluator",
            "visualize_projection",
        ],
    },
    "eigen_direction/eigen_steering.py": {
        "type": "Module Core",
        "lines": 405,
        "purpose": "Compute eigenvectors and apply steering interventions",
        "classes": [
            "EigenDirectionCalculator",
            "SteeringInterventions",
            "SteeringEvaluator",
        ],
        "functions": ["visualize_projection"],
        "key_methods": [
            "center_activations()",
            "compute_pca_direction()",
            "compute_full_eigenspace()",
            "make_steering_hook()",
            "register_steering_hooks()",
            "calculate_rejection_rate()",
            "evaluate_with_steering()",
            "evaluate_multiple_alphas()",
        ],
    },
    
    # Example Files
    "examples/1_data_collection_example.py": {
        "type": "Example Script",
        "lines": 120,
        "purpose": "Demonstrate data collection module usage",
        "examples": 5,
        "topics": [
            "Simple dataset split",
            "Advanced loading",
            "Save and load",
            "Custom filtering",
            "Subset creation",
        ],
    },
    "examples/2_activation_extraction_example.py": {
        "type": "Example Script",
        "lines": 165,
        "purpose": "Demonstrate activation extraction module usage",
        "examples": 5,
        "topics": [
            "Single file extraction",
            "Batch aggregation",
            "All-labels aggregation",
            "Load pre-aggregated",
            "Dimension handling",
        ],
    },
    "examples/3_layer_scaling_example.py": {
        "type": "Example Script",
        "lines": 190,
        "purpose": "Demonstrate layer scaling module usage",
        "examples": 6,
        "topics": [
            "Hook registration",
            "Single experiment",
            "Baseline comparison",
            "Multiple factors",
            "JSON prompts",
            "Output analysis",
        ],
    },
    "examples/4_eigen_steering_example.py": {
        "type": "Example Script",
        "lines": 270,
        "purpose": "Demonstrate eigen steering module usage",
        "examples": 8,
        "topics": [
            "Direction computation",
            "Eigenspace calculation",
            "Hook registration",
            "Single alpha evaluation",
            "Multi-alpha sweep",
            "Safe/unsafe evaluation",
            "Visualization",
            "Complete workflow",
        ],
    },
    
    # Documentation Files
    "README.md": {
        "type": "Documentation",
        "lines": 850,
        "purpose": "Complete project documentation",
        "sections": [
            "Project Structure",
            "Module Descriptions",
            "Usage Examples",
            "Configuration",
            "Dependencies",
            "Tips & Best Practices",
            "Future Enhancements",
        ],
    },
    "QUICKSTART.md": {
        "type": "Documentation",
        "lines": 350,
        "purpose": "Quick reference and getting started guide",
        "sections": [
            "Installation",
            "Quick Examples",
            "Common Workflows",
            "Troubleshooting",
            "Configuration Tips",
            "Performance Notes",
        ],
    },
    "REFACTORING_SUMMARY.md": {
        "type": "Documentation",
        "lines": 400,
        "purpose": "Summary of refactoring work completed",
        "sections": [
            "Overview",
            "Directory Structure",
            "Modules Overview",
            "Code Statistics",
            "Benefits",
            "Migration Guide",
        ],
    },
    
    # Configuration and Integration Files
    "config.py": {
        "type": "Configuration",
        "lines": 280,
        "purpose": "Centralized configuration for all experiments",
        "sections": [
            "Model Configuration",
            "Dataset Configuration",
            "Activation Extraction Config",
            "Layer Scaling Config",
            "Eigen Direction Config",
            "Output Configuration",
            "Experimental Parameters",
            "Advanced Parameters",
        ],
        "functions": [
            "get_config_dict()",
            "print_config()",
            "validate_config()",
        ],
    },
    "main_pipeline.py": {
        "type": "Integration Script",
        "lines": 320,
        "purpose": "Complete end-to-end pipeline integration",
        "classes": ["VisionSafetyAnalysisPipeline"],
        "key_methods": [
            "stage_1_data_collection()",
            "stage_2_activation_extraction()",
            "stage_3_layer_scaling()",
            "stage_4_eigen_steering()",
            "save_summary()",
        ],
    },
    
    # Project Metadata
    "__init__.py": {
        "type": "Project Init",
        "lines": 30,
        "purpose": "Project initialization and main exports",
        "imports": "All public classes from all modules",
        "version": "1.0.0",
    },
    "requirements.txt": {
        "type": "Dependencies",
        "lines": 7,
        "purpose": "Python package requirements",
        "packages": [
            "torch>=2.0.0",
            "transformers>=4.36.0",
            "datasets>=2.14.0",
            "pillow>=10.0.0",
            "matplotlib>=3.7.0",
            "numpy>=1.24.0",
            "tqdm>=4.66.0",
        ],
    },
    "VLM_Safety.ipynb": {
        "type": "Reference",
        "purpose": "Original notebook (kept for reference)",
        "lines": 4755,
    },
}


# ==============================================================================
# SUMMARY STATISTICS
# ==============================================================================

STATISTICS = {
    "total_files": len(FILES),
    "total_lines": sum(
        f.get("lines", 0) for f in FILES.values() if f.get("type") != "Reference"
    ),
    "modules": {
        "data_collection": {
            "files": 2,
            "lines": 217,
            "classes": 1,
            "functions": 1,
        },
        "activation_extraction": {
            "files": 2,
            "lines": 252,
            "classes": 1,
            "functions": 1,
        },
        "layer_scaling": {
            "files": 2,
            "lines": 280,
            "classes": 2,
            "functions": 1,
        },
        "eigen_direction": {
            "files": 2,
            "lines": 417,
            "classes": 3,
            "functions": 1,
        },
    },
    "examples": {
        "files": 4,
        "lines": 745,
        "total_examples": 24,
    },
    "documentation": {
        "files": 4,
        "lines": 1880,
    },
}


# ==============================================================================
# FILE CATEGORIZATION
# ==============================================================================

CATEGORIES = {
    "Core Modules": [
        "data_collection/data_loader.py",
        "activation_extraction/activation_extractor.py",
        "layer_scaling/scaling_experiments.py",
        "eigen_direction/eigen_steering.py",
    ],
    "Module Initializers": [
        "data_collection/__init__.py",
        "activation_extraction/__init__.py",
        "layer_scaling/__init__.py",
        "eigen_direction/__init__.py",
        "__init__.py",
    ],
    "Example Scripts": [
        "examples/1_data_collection_example.py",
        "examples/2_activation_extraction_example.py",
        "examples/3_layer_scaling_example.py",
        "examples/4_eigen_steering_example.py",
    ],
    "Documentation": [
        "README.md",
        "QUICKSTART.md",
        "REFACTORING_SUMMARY.md",
        "FILE_MANIFEST.md",
    ],
    "Configuration": [
        "config.py",
        "requirements.txt",
    ],
    "Integration": [
        "main_pipeline.py",
    ],
    "Reference": [
        "VLM_Safety.ipynb",
    ],
}


# ==============================================================================
# DEPENDENCIES BETWEEN MODULES
# ==============================================================================

DEPENDENCIES = {
    "data_collection/data_loader.py": [
        "datasets",
    ],
    "activation_extraction/activation_extractor.py": [
        "torch",
        "tqdm",
        "glob",
        "gc",
    ],
    "layer_scaling/scaling_experiments.py": [
        "torch",
        "tqdm",
        "json",
        "re",
        "gc",
    ],
    "eigen_direction/eigen_steering.py": [
        "torch",
        "numpy",
        "matplotlib",
        "pillow",
        "tqdm",
        "json",
        "re",
        "gc",
    ],
    "main_pipeline.py": [
        "data_collection",
        "activation_extraction",
        "layer_scaling",
        "eigen_direction",
    ],
}


# ==============================================================================
# USAGE QUICK REFERENCE
# ==============================================================================

USAGE_GUIDE = """
Quick Start
-----------

1. Install dependencies:
   pip install -r requirements.txt

2. Import modules:
   from data_collection import DataLoader
   from activation_extraction import ActivationExtractor
   from layer_scaling import RefusalExperiment
   from eigen_direction import EigenDirectionCalculator

3. Use basic example:
   loader = DataLoader()
   dataset = loader.load_dataset()
   
4. Run complete pipeline:
   python main_pipeline.py

5. See examples:
   python examples/1_data_collection_example.py
   python examples/2_activation_extraction_example.py
   python examples/3_layer_scaling_example.py
   python examples/4_eigen_steering_example.py


File Organization
-----------------

Use this checklist to verify all files are present:

Core Modules (8 files):
  ✓ data_collection/__init__.py
  ✓ data_collection/data_loader.py
  ✓ activation_extraction/__init__.py
  ✓ activation_extraction/activation_extractor.py
  ✓ layer_scaling/__init__.py
  ✓ layer_scaling/scaling_experiments.py
  ✓ eigen_direction/__init__.py
  ✓ eigen_direction/eigen_steering.py

Examples (4 files):
  ✓ examples/1_data_collection_example.py
  ✓ examples/2_activation_extraction_example.py
  ✓ examples/3_layer_scaling_example.py
  ✓ examples/4_eigen_steering_example.py

Documentation (4 files):
  ✓ README.md
  ✓ QUICKSTART.md
  ✓ REFACTORING_SUMMARY.md
  ✓ FILE_MANIFEST.md

Configuration (3 files):
  ✓ config.py
  ✓ requirements.txt
  ✓ __init__.py

Integration (1 file):
  ✓ main_pipeline.py

Reference (1 file):
  ✓ VLM_Safety.ipynb
"""


if __name__ == "__main__":
    # Print summary
    print("\n" + "=" * 70)
    print("FILE MANIFEST - Vision Safety Analysis")
    print("=" * 70)
    
    print(f"\nTotal Files: {STATISTICS['total_files']}")
    print(f"Total Lines of Code: {STATISTICS['total_lines']:,}")
    
    print("\nModules:")
    for module, stats in STATISTICS['modules'].items():
        print(f"  {module}: {stats['lines']} lines, "
              f"{stats['classes']} classes, {stats['functions']} function(s)")
    
    print("\nExamples:")
    print(f"  {STATISTICS['examples']['files']} files, "
          f"{STATISTICS['examples']['total_examples']} total examples")
    
    print("\nDocumentation:")
    print(f"  {STATISTICS['documentation']['files']} files, "
          f"{STATISTICS['documentation']['lines']} total lines")
    
    print("\n" + "=" * 70)
    print("For detailed information, see README.md or QUICKSTART.md")
    print("=" * 70 + "\n")
