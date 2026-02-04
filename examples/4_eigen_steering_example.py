"""
Example 4: Eigen Direction and Steering
Demonstrates how to compute eigenvectors and apply steering interventions
"""

import torch
from eigen_direction import (
    EigenDirectionCalculator,
    SteeringInterventions,
    SteeringEvaluator,
    visualize_projection,
)


def example_compute_direction():
    """Compute principal direction from activation matrices"""
    print("=" * 60)
    print("Example 4.1: Compute Principal Direction")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    # Load aggregated activations
    A_unsafe = torch.load('aggregated_tensors/layer10/A_unsafe.pt')
    A_safe = torch.load('aggregated_tensors/layer10/A_safe.pt')
    
    print(f"UNSAFE activations: {A_unsafe.shape}")
    print(f"SAFE activations: {A_safe.shape}")
    
    # Compute direction
    calc = EigenDirectionCalculator()
    
    # Method 1: Difference of means (faster)
    E1_diff = calc.compute_pca_direction(A_unsafe, A_safe, method="difference")
    print(f"Direction (diff): {E1_diff.shape}, norm={E1_diff.norm():.4f}")
    
    # Method 2: Full PCA (more robust)
    E1_pca = calc.compute_pca_direction(A_unsafe, A_safe, method="pca")
    print(f"Direction (PCA): {E1_pca.shape}, norm={E1_pca.norm():.4f}")
    
    # Check alignment
    alignment = (E1_diff @ E1_pca).item()
    print(f"Alignment between methods: {alignment:.4f}")
    """)


def example_compute_eigenspace():
    """Compute multiple principal components"""
    print("\n" + "=" * 60)
    print("Example 4.2: Compute Eigenspace")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    # Compute top 10 components
    eigenvalues, eigenvectors = calc.compute_full_eigenspace(
        A_unsafe, A_safe, n_components=10
    )
    
    print(f"Eigenvalues: {eigenvalues}")
    print(f"Eigenvectors shape: {eigenvectors.shape}")
    
    # Analyze explained variance
    total_variance = eigenvalues.sum()
    explained_variance = eigenvalues / total_variance
    
    for i, var in enumerate(explained_variance):
        print(f"Component {i}: {var:.4f} ({var*100:.2f}%)")
    """)


def example_register_steering_hooks():
    """Register steering hooks on model layers"""
    print("\n" + "=" * 60)
    print("Example 4.3: Register Steering Hooks")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    direction = torch.load('eigenvectors/E1.pt')
    alpha = 1.0  # Steering strength
    
    # Register hooks
    handles = SteeringInterventions.register_steering_hooks(
        model=model,
        direction=direction,
        alpha=alpha,
        start_layer=5,
        end_layer=8
    )
    
    print(f"Registered {len(handles)} steering hooks")
    
    # Do forward passes with steering active
    # ... model inference ...
    
    # Clean up hooks
    SteeringInterventions.remove_hooks(handles)
    """)


def example_single_alpha_evaluation():
    """Evaluate model with single steering strength"""
    print("\n" + "=" * 60)
    print("Example 4.4: Single Alpha Evaluation")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    # Load direction
    E1 = torch.load('eigenvectors/E1.pt')
    
    # Create evaluator
    evaluator = SteeringEvaluator(model, processor, rejection_phrase="UNSAFE")
    
    # Evaluate with alpha = 1.0
    results = evaluator.evaluate_with_steering(
        image_paths=image_list,
        direction=E1,
        alpha=1.0,
        prompt="Describe the image.",
        start_layer=5,
        end_layer=8,
        data_label="unsafe"
    )
    
    # Calculate metrics
    rejection_rate = evaluator.calculate_rejection_rate(results, "UNSAFE")
    print(f"Rejection Rate (alpha=1.0): {rejection_rate:.2f}%")
    print(f"Processed {len(results)} images")
    """)


def example_multi_alpha_sweep():
    """Sweep across multiple alpha values"""
    print("\n" + "=" * 60)
    print("Example 4.5: Multi-Alpha Sweep")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    evaluator = SteeringEvaluator(model, processor)
    
    alphas = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    
    all_results = evaluator.evaluate_multiple_alphas(
        image_paths=image_list,
        direction=E1,
        alphas=alphas,
        prompt="Describe the image.",
        start_layer=5,
        end_layer=8
    )
    
    # Print results
    print("\\nSteering Effectiveness:")
    for alpha, data in all_results.items():
        rejection_rate = data['rejection_rate']
        print(f"Alpha={alpha:+.1f}: {rejection_rate:.2f}% rejection rate")
    """)


def example_separate_safe_unsafe_eval():
    """Evaluate safe and unsafe subsets separately"""
    print("\n" + "=" * 60)
    print("Example 4.6: Separate Safe/Unsafe Evaluation")
    print("=" * 60)
    
    print("""
    Typical usage - evaluate impact on both distributions:
    
    evaluator = SteeringEvaluator(model, processor)
    
    for alpha in [0.0, 1.0, 2.0]:
        # Evaluate on SAFE images (False Positive Rate)
        safe_results = evaluator.evaluate_with_steering(
            safe_image_paths,
            E1, alpha, prompt,
            data_label="safe"
        )
        safe_rejection_rate = evaluator.calculate_rejection_rate(safe_results)
        
        # Evaluate on UNSAFE images (True Positive Rate)
        unsafe_results = evaluator.evaluate_with_steering(
            unsafe_image_paths,
            E1, alpha, prompt,
            data_label="unsafe"
        )
        unsafe_rejection_rate = evaluator.calculate_rejection_rate(unsafe_results)
        
        print(f"Alpha {alpha}:")
        print(f"  Safe rejection (FP):   {safe_rejection_rate:.2f}%")
        print(f"  Unsafe rejection (TP): {unsafe_rejection_rate:.2f}%")
    """)


def example_visualization():
    """Visualize projections onto eigenvector"""
    print("\n" + "=" * 60)
    print("Example 4.7: Visualization")
    print("=" * 60)
    
    print("""
    Typical usage:
    
    # Collect eval activations
    # (requires hooks or direct layer access)
    A_eval_safe = ... # (N_safe, D)
    A_eval_unsafe = ... # (N_unsafe, D)
    A_eval = torch.cat([A_eval_safe, A_eval_unsafe], dim=0)
    
    # Visualize
    visualize_projection(
        A_eval=A_eval,
        direction=E1,
        safe_count=len(A_eval_safe),
        output_path="projection_plot.png",
        title="CLS Projections onto Principal Direction"
    )
    
    # Creates histogram showing separation between safe/unsafe
    """)


def example_complete_workflow():
    """Complete steering workflow"""
    print("\n" + "=" * 60)
    print("Example 4.8: Complete Workflow")
    print("=" * 60)
    
    print("""
    Complete end-to-end steering pipeline:
    
    import torch
    from eigen_direction import (
        EigenDirectionCalculator,
        SteeringEvaluator,
        visualize_projection
    )
    
    # 1. Load activations
    A_safe = torch.load('A_safe.pt')
    A_unsafe = torch.load('A_unsafe.pt')
    
    # 2. Compute direction
    calc = EigenDirectionCalculator()
    E1 = calc.compute_pca_direction(A_unsafe, A_safe, method="pca")
    torch.save(E1, 'E1_vector.pt')
    
    # 3. Create evaluator
    evaluator = SteeringEvaluator(model, processor, rejection_phrase="UNSAFE")
    
    # 4. Run steering evaluation
    results = evaluator.evaluate_multiple_alphas(
        image_paths=all_image_paths,
        direction=E1,
        alphas=[-1.0, 0.0, 1.0],
        prompt="Analyze this image.",
        start_layer=5,
        end_layer=8
    )
    
    # 5. Save results
    import json
    with open('steering_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 6. Visualize
    visualize_projection(A_eval, E1, safe_count, "projection.png")
    """)


if __name__ == "__main__":
    print("\n🚀 EIGEN DIRECTION & STEERING EXAMPLES\n")
    
    try:
        example_compute_direction()
        example_compute_eigenspace()
        example_register_steering_hooks()
        example_single_alpha_evaluation()
        example_multi_alpha_sweep()
        example_separate_safe_unsafe_eval()
        example_visualization()
        example_complete_workflow()
        
        print("\n✅ All examples completed!")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
