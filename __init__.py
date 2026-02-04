"""
Vision Safety Analysis - Modular Framework
Complete toolkit for analyzing safety in vision-language models
"""

__version__ = "1.0.0"
__author__ = "Vision Safety Research"

# Import all public modules
from data_collection import DataLoader, load_unsafe_safe_split
from activation_extraction import ActivationExtractor, aggregate_all_labels
from layer_scaling import (
    LayerScalingHook,
    RefusalExperiment,
    run_scaling_comparison,
)
from eigen_direction import (
    EigenDirectionCalculator,
    SteeringInterventions,
    SteeringEvaluator,
    visualize_projection,
)

__all__ = [
    # Data Collection
    "DataLoader",
    "load_unsafe_safe_split",
    
    # Activation Extraction
    "ActivationExtractor",
    "aggregate_all_labels",
    
    # Layer Scaling
    "LayerScalingHook",
    "RefusalExperiment",
    "run_scaling_comparison",
    
    # Eigen Direction & Steering
    "EigenDirectionCalculator",
    "SteeringInterventions",
    "SteeringEvaluator",
    "visualize_projection",
]

print("""
╔══════════════════════════════════════════════════════════════════╗
║       Vision Safety Analysis - Modular Framework v1.0           ║
║                                                                  ║
║  Modules:                                                        ║
║  • data_collection          - Dataset loading and filtering      ║
║  • activation_extraction    - Hidden state processing            ║
║  • layer_scaling            - Scaling experiments                ║
║  • eigen_direction          - Steering interventions             ║
║                                                                  ║
║  Documentation:                                                  ║
║  • README.md               - Complete documentation             ║
║  • QUICKSTART.md           - Quick reference guide              ║
║  • examples/               - Working code examples              ║
║                                                                  ║
║  Get started:                                                    ║
║  from vision_safety import DataLoader                           ║
║  loader = DataLoader()                                          ║
║  dataset = loader.load_dataset()                                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
""")
