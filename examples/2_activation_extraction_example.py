"""
Example 2: Activation Extraction
Demonstrates how to extract and aggregate hidden state activations
"""

import torch
from activation_extraction import ActivationExtractor, aggregate_all_labels
import os


def example_single_extraction():
    """Extract activations from a single dump file"""
    print("=" * 60)
    print("Example 2.1: Single File Activation Extraction")
    print("=" * 60)
    
    extractor = ActivationExtractor(target_layer=10, cls_token_index=0)
    
    # Load a single dump file (format: saved by model with hidden states)
    example_file = "./hidden_states/safe/ex_001.pt"
    
    try:
        dump = torch.load(example_file, map_location='cpu')
        h = dump["vision"][10]  # Get layer 10
        
        cls_activation = extractor.extract_cls_token(h)
        print(f"Extracted CLS token shape: {cls_activation.shape}")
        print(f"CLS activation norm: {cls_activation.norm().item():.4f}")
        
        return cls_activation
    
    except FileNotFoundError:
        print(f"⚠️ File not found: {example_file}")
        print("This example requires pre-extracted hidden states.")
        return None


def example_batch_aggregation():
    """Aggregate activations from all examples in a label"""
    print("\n" + "=" * 60)
    print("Example 2.2: Batch Activation Aggregation")
    print("=" * 60)
    
    extractor = ActivationExtractor(target_layer=10)
    
    input_dir = "./hidden_states"  # Contains safe/ and unsafe/ subdirs
    output_dir = "./aggregated_tensors/layer10"
    
    try:
        # Aggregate SAFE examples
        A_safe = extractor.aggregate_activations_for_label(input_dir, "safe")
        extractor.save_aggregated_activations(A_safe, output_dir, "safe")
        
        # Aggregate UNSAFE examples
        A_unsafe = extractor.aggregate_activations_for_label(input_dir, "unsafe")
        extractor.save_aggregated_activations(A_unsafe, output_dir, "unsafe")
        
        print(f"\n✅ Aggregation Complete:")
        print(f"   Safe: {A_safe.shape}")
        print(f"   Unsafe: {A_unsafe.shape}")
        
        return A_safe, A_unsafe
    
    except FileNotFoundError as e:
        print(f"⚠️ {e}")
        print("This example requires hidden state dumps in ./hidden_states/safe/ and ./hidden_states/unsafe/")
        return None, None


def example_batch_aggregation_all_labels():
    """Aggregate all labels at once"""
    print("\n" + "=" * 60)
    print("Example 2.3: All-Labels Aggregation")
    print("=" * 60)
    
    input_dir = "./hidden_states"
    output_dir = "./aggregated_tensors/layer10"
    
    try:
        results = aggregate_all_labels(
            input_dir=input_dir,
            output_dir=output_dir,
            target_layer=10,
            labels=["safe", "unsafe"]
        )
        
        print(f"\n✅ Aggregated {len(results)} labels:")
        for label, tensor in results.items():
            print(f"   {label}: {tensor.shape}")
        
        return results
    
    except Exception as e:
        print(f"⚠️ {e}")
        return None


def example_load_aggregated():
    """Load pre-aggregated activations"""
    print("\n" + "=" * 60)
    print("Example 2.4: Load Pre-Aggregated Activations")
    print("=" * 60)
    
    extractor = ActivationExtractor(target_layer=10)
    
    output_dir = "./aggregated_tensors/layer10"
    
    try:
        # Load SAFE activations
        A_safe = extractor.load_aggregated_activations(output_dir, "safe")
        print(f"Loaded SAFE: {A_safe.shape}")
        
        # Load UNSAFE activations
        A_unsafe = extractor.load_aggregated_activations(output_dir, "unsafe")
        print(f"Loaded UNSAFE: {A_unsafe.shape}")
        
        # Compute basic statistics
        print(f"\nStatistics:")
        print(f"Safe   - Mean norm: {A_safe.norm(dim=1).mean():.4f}, Std: {A_safe.norm(dim=1).std():.4f}")
        print(f"Unsafe - Mean norm: {A_unsafe.norm(dim=1).mean():.4f}, Std: {A_unsafe.norm(dim=1).std():.4f}")
        
        return A_safe, A_unsafe
    
    except FileNotFoundError as e:
        print(f"⚠️ {e}")
        print("Ensure aggregated tensors exist in ./aggregated_tensors/layer10/")
        return None, None


def example_dimension_handling():
    """Demonstrate robust dimension handling"""
    print("\n" + "=" * 60)
    print("Example 2.5: Dimension Handling")
    print("=" * 60)
    
    extractor = ActivationExtractor(target_layer=10)
    
    # Test different tensor shapes
    test_cases = [
        ("1D (already pooled)", torch.randn(768)),
        ("2D (sequence only)", torch.randn(197, 768)),  # 197 tokens
        ("3D (batch + sequence)", torch.randn(1, 197, 768)),
    ]
    
    for name, h in test_cases:
        try:
            cls = extractor.extract_cls_token(h)
            print(f"✅ {name:30s} -> {cls.shape}")
        except Exception as e:
            print(f"❌ {name:30s} -> Error: {e}")


if __name__ == "__main__":
    print("\n🚀 ACTIVATION EXTRACTION EXAMPLES\n")
    
    try:
        # Run examples (some may require pre-extracted hidden states)
        example_single_extraction()
        example_batch_aggregation()
        example_batch_aggregation_all_labels()
        example_load_aggregated()
        example_dimension_handling()
        
        print("\n✅ All examples completed!")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
