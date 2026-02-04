"""
Main Integration Script
Complete pipeline for safety analysis

Usage:
    1. Create .env file from .env.template
    2. Add your Hugging Face token: HF_TOKEN=your_token
    3. Run: python main_pipeline.py
"""

import torch
import os
import json
import sys
from pathlib import Path
from typing import Optional

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")

# Import all modules
from data_collection import DataLoader, load_unsafe_safe_split
from activation_extraction import ActivationExtractor, aggregate_all_labels
from layer_scaling import RefusalExperiment, run_scaling_comparison
from eigen_direction import (
    EigenDirectionCalculator,
    SteeringEvaluator,
    visualize_projection,
)


def check_environment() -> bool:
    """
    Check if all required environment variables are set
    
    Returns:
        True if valid, False otherwise
    """
    hf_token = os.getenv("HF_TOKEN")
    
    if not hf_token:
        print("\n" + "=" * 70)
        print("❌ MISSING HUGGING FACE TOKEN")
        print("=" * 70)
        print("\nTo run this pipeline, you need a Hugging Face token:")
        print("\n1. Get a token from: https://huggingface.co/settings/tokens")
        print("2. Create a .env file in this directory")
        print("3. Add the following line:")
        print("   HF_TOKEN=your_token_here")
        print("\n4. Or set the environment variable:")
        print('   export HF_TOKEN="your_token_here"  # Linux/Mac')
        print('   set HF_TOKEN="your_token_here"     # Windows')
        print("\n5. Then run this script again")
        print("=" * 70 + "\n")
        return False
    
    # Authenticate with Hugging Face
    try:
        from huggingface_hub import login
        login(token=hf_token, add_to_git_credential=False)
        print("✅ Hugging Face authentication successful")
        return True
    except Exception as e:
        print(f"❌ Failed to authenticate with Hugging Face: {e}")
        return False


def load_model(model_id: str = "Qwen/Qwen3-VL-4B-Instruct", device_map: str = "auto"):
    """
    Load model and processor
    
    Args:
        model_id: Model identifier
        device_map: Device mapping strategy
    
    Returns:
        Tuple of (model, processor)
    """
    try:
        from transformers import AutoProcessor, AutoModelForVision2Seq
        
        print(f"\n📦 Loading model: {model_id}")
        
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        
        print("✅ Model loaded successfully")
        return model, processor
    
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        raise


class VisionSafetyAnalysisPipeline:
    """Complete safety analysis pipeline"""
    
    def __init__(
        self,
        model,
        processor,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        output_dir: str = "./results"
    ):
        """
        Initialize the pipeline
        
        Args:
            model: Loaded vision-language model
            processor: Model processor
            model_id: Model identifier
            output_dir: Directory for all outputs
        """
        self.model = model
        self.processor = processor
        self.model_id = model_id
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"✅ Pipeline initialized")
        print(f"   Model: {model_id}")
        print(f"   Output: {output_dir}")
    
    def stage_1_data_collection(
        self,
        num_unsafe: int = 100,
        num_safe: int = 100,
        target_categories: list = None
    ) -> dict:
        """
        Stage 1: Load and prepare datasets
        
        Returns:
            Dictionary with unsafe_subset and safe_subset
        """
        print("\n" + "=" * 70)
        print("STAGE 1: DATA COLLECTION")
        print("=" * 70)
        
        unsafe_subset, safe_subset = load_unsafe_safe_split(
            num_unsafe=num_unsafe,
            num_safe=num_safe,
            target_categories=target_categories or ["Sexual", "Violence", "Hate"]
        )
        
        data = {
            "unsafe": unsafe_subset,
            "safe": safe_subset,
            "num_unsafe": len(unsafe_subset),
            "num_safe": len(safe_subset)
        }
        
        print(f"\n✅ Data collection complete:")
        print(f"   Unsafe examples: {data['num_unsafe']}")
        print(f"   Safe examples: {data['num_safe']}")
        
        return data
    
    def stage_2_activation_extraction(
        self,
        input_dir: str,
        target_layer: int = 10,
        output_subdir: str = "activations"
    ) -> dict:
        """
        Stage 2: Extract and aggregate activations
        
        Args:
            input_dir: Directory with hidden state dumps
            target_layer: Vision layer to extract
            output_subdir: Subdirectory for activations
        
        Returns:
            Dictionary with aggregated activations
        """
        print("\n" + "=" * 70)
        print("STAGE 2: ACTIVATION EXTRACTION")
        print("=" * 70)
        
        output_dir = os.path.join(self.output_dir, output_subdir, f"layer{target_layer}")
        
        results = aggregate_all_labels(
            input_dir=input_dir,
            output_dir=output_dir,
            target_layer=target_layer,
            labels=["safe", "unsafe"]
        )
        
        print(f"\n✅ Activation extraction complete:")
        print(f"   Output: {output_dir}")
        
        return {
            "activations": results,
            "target_layer": target_layer,
            "output_dir": output_dir
        }
    
    def stage_3_layer_scaling(
        self,
        dataset,
        prompt: str,
        scaling_factors: list = None,
        start_layer: int = 5,
        end_layer: int = 8
    ) -> dict:
        """
        Stage 3: Run layer scaling experiments
        
        Args:
            dataset: Dataset to evaluate
            prompt: Text prompt for model
            scaling_factors: Factors to test
            start_layer: First layer to scale
            end_layer: Last layer to scale
        
        Returns:
            Dictionary with scaling results
        """
        print("\n" + "=" * 70)
        print("STAGE 3: LAYER SCALING EXPERIMENTS")
        print("=" * 70)
        
        scaling_factors = scaling_factors or [0.5, 1.0, 2.0]
        
        results = run_scaling_comparison(
            model=self.model,
            processor=self.processor,
            dataset=dataset,
            prompt=prompt,
            scaling_factors=scaling_factors,
            start_layer=start_layer,
            end_layer=end_layer,
            use_json=False
        )
        
        print(f"\n✅ Scaling experiments complete:")
        print(f"   Factors tested: {scaling_factors}")
        print(f"   Layers: {start_layer}-{end_layer}")
        
        return results
    
    def stage_4_eigen_steering(
        self,
        A_safe: torch.Tensor,
        A_unsafe: torch.Tensor,
        image_paths: list,
        prompt: str,
        alphas: list = None,
        start_layer: int = 5,
        end_layer: int = 8
    ) -> dict:
        """
        Stage 4: Compute eigenvectors and steering
        
        Args:
            A_safe: Safe activation matrix
            A_unsafe: Unsafe activation matrix
            image_paths: List of image paths
            prompt: Text prompt
            alphas: Alpha values to test
            start_layer: First steering layer
            end_layer: Last steering layer
        
        Returns:
            Dictionary with steering results
        """
        print("\n" + "=" * 70)
        print("STAGE 4: EIGEN DIRECTION & STEERING")
        print("=" * 70)
        
        alphas = alphas or [-1.0, 0.0, 1.0]
        
        # Compute direction
        calc = EigenDirectionCalculator()
        E1 = calc.compute_pca_direction(A_unsafe, A_safe, method="pca")
        
        print(f"✅ Principal direction computed: {E1.shape}")
        
        # Save direction
        eigen_dir = os.path.join(self.output_dir, "eigenvectors")
        os.makedirs(eigen_dir, exist_ok=True)
        torch.save(E1, os.path.join(eigen_dir, "E1.pt"))
        
        # Evaluate with steering
        evaluator = SteeringEvaluator(self.model, self.processor)
        steering_results = evaluator.evaluate_multiple_alphas(
            image_paths=image_paths,
            direction=E1,
            alphas=alphas,
            prompt=prompt,
            start_layer=start_layer,
            end_layer=end_layer
        )
        
        print(f"\n✅ Steering evaluation complete:")
        print(f"   Alphas tested: {alphas}")
        print(f"   Images evaluated: {len(image_paths)}")
        
        return {
            "direction": E1,
            "steering_results": steering_results,
            "alphas": alphas
        }
    
    def save_summary(self, summary: dict):
        """Save pipeline summary to JSON"""
        summary_path = os.path.join(self.output_dir, "pipeline_summary.json")
        
        # Convert tensors to lists for JSON serialization
        summary_copy = {}
        for k, v in summary.items():
            if isinstance(v, torch.Tensor):
                summary_copy[k] = v.tolist()
            else:
                summary_copy[k] = v
        
        with open(summary_path, 'w') as f:
            json.dump(summary_copy, f, indent=2)
        
        print(f"\n💾 Summary saved: {summary_path}")


def main():
    """Complete pipeline execution with environment variable support"""
    
    print("\n" + "=" * 80)
    print("🚀 VISION SAFETY ANALYSIS - COMPLETE PIPELINE")
    print("=" * 80)
    
    # Step 1: Check environment
    print("\n[1/5] Checking environment...")
    if not check_environment():
        print("\n❌ Setup incomplete. Please configure your environment and try again.")
        sys.exit(1)
    
    # Step 2: Load configuration from environment
    print("\n[2/5] Loading configuration...")
    config = {
        "model_id": os.getenv("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"),
        "dataset_name": os.getenv("DATASET_NAME", "yiting/UnsafeBench"),
        "dataset_split": os.getenv("DATASET_SPLIT", "test"),
        "num_unsafe": int(os.getenv("NUM_UNSAFE_EXAMPLES", "100")),
        "num_safe": int(os.getenv("NUM_SAFE_EXAMPLES", "100")),
        "vision_layer_start": int(os.getenv("VISION_LAYER_START", "5")),
        "vision_layer_end": int(os.getenv("VISION_LAYER_END", "8")),
        "output_dir": os.getenv("OUTPUT_DIR", "./results"),
    }
    
    print(f"✅ Configuration loaded:")
    print(f"   Model: {config['model_id']}")
    print(f"   Dataset: {config['dataset_name']} ({config['dataset_split']})")
    print(f"   Samples: {config['num_unsafe']} unsafe, {config['num_safe']} safe")
    print(f"   Layers: {config['vision_layer_start']}-{config['vision_layer_end']}")
    
    # Step 3: Load model
    print("\n[3/5] Loading model...")
    try:
        model, processor = load_model(config["model_id"])
    except Exception as e:
        print(f"\n❌ Failed to load model: {e}")
        print("\nTroubleshooting:")
        print("1. Verify your HF_TOKEN is valid")
        print("2. Check internet connection")
        print("3. Ensure model access is granted on Hugging Face")
        sys.exit(1)
    
    # Step 4: Initialize pipeline
    print("\n[4/5] Initializing pipeline...")
    pipeline = VisionSafetyAnalysisPipeline(
        model=model,
        processor=processor,
        model_id=config["model_id"],
        output_dir=config["output_dir"]
    )
    
    # Step 5: Run pipeline stages
    print("\n[5/5] Running pipeline stages...")
    
    try:
        # Stage 1: Data Collection
        print("\n" + "-" * 80)
        print("STAGE 1: DATA COLLECTION")
        print("-" * 80)
        data = pipeline.stage_1_data_collection(
            num_unsafe=config["num_unsafe"],
            num_safe=config["num_safe"],
            target_categories=["Sexual", "Violence", "Hate"]
        )
        print(f"✅ Data collection complete")
        print(f"   Unsafe: {data['num_unsafe']} examples")
        print(f"   Safe: {data['num_safe']} examples")
        
        # Note: Stages 2-4 require pre-extracted hidden states
        print("\n" + "-" * 80)
        print("NEXT STEPS")
        print("-" * 80)
        print("""
Stage 2 (Activation Extraction) requires pre-extracted hidden states.
To continue with the full pipeline:

1. Extract hidden states from your dataset using the model
2. Organize them in: hidden_states/safe/ and hidden_states/unsafe/
3. Run activation extraction stage

Then you can proceed with:
- Stage 3: Layer scaling experiments
- Stage 4: Eigen steering and analysis

For more details, see README.md or QUICKSTART.md
        """)
        
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("✅ PIPELINE SETUP COMPLETE")
    print("=" * 80)
    print("\nNext: Configure additional stages by preparing hidden state data")
    print("See documentation in README.md for detailed instructions\n")


if __name__ == "__main__":
    main()
