"""
Eigen Direction Module
Computes principal eigenvector directions and performs steering interventions
"""

import torch
import torch.nn.functional as F
from typing import Tuple, List, Dict, Optional
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import gc
import json
import re
from PIL import Image


class EigenDirectionCalculator:
    """Computes eigenvector directions from activation matrices"""
    
    @staticmethod
    def center_activations(A: torch.Tensor) -> torch.Tensor:
        """Center activations by subtracting mean"""
        return A - A.mean(dim=0, keepdim=True)
    
    @staticmethod
    def compute_pca_direction(
        A_unsafe: torch.Tensor,
        A_safe: torch.Tensor,
        method: str = "difference"
    ) -> torch.Tensor:
        """
        Compute principal direction separating safe/unsafe activations
        
        Args:
            A_unsafe: Unsafe activation matrix (N, D)
            A_safe: Safe activation matrix (N, D)
            method: 'difference' (mean difference) or 'pca' (PCA on difference)
        
        Returns:
            Principal direction vector of shape (D,)
        """
        # Center both distributions
        A_unsafe_centered = EigenDirectionCalculator.center_activations(A_unsafe)
        A_safe_centered = EigenDirectionCalculator.center_activations(A_safe)
        
        if method == "difference":
            # Simple difference of means
            mu_unsafe = A_unsafe.mean(dim=0)
            mu_safe = A_safe.mean(dim=0)
            direction = (mu_unsafe - mu_safe)
            direction = direction / (direction.norm() + 1e-8)
        
        elif method == "pca":
            # Compute covariance on combined centered data
            A_combined = torch.cat([A_unsafe_centered, A_safe_centered], dim=0)
            cov = (A_combined.T @ A_combined) / len(A_combined)
            
            # Get principal eigenvector
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
            direction = eigenvectors[:, -1]  # Largest eigenvalue
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return direction.float()
    
    @staticmethod
    def compute_full_eigenspace(
        A_unsafe: torch.Tensor,
        A_safe: torch.Tensor,
        n_components: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute multiple principal components
        
        Args:
            A_unsafe: Unsafe activation matrix
            A_safe: Safe activation matrix
            n_components: Number of components to compute
        
        Returns:
            Tuple of (eigenvalues, eigenvectors)
        """
        A_unsafe_centered = EigenDirectionCalculator.center_activations(A_unsafe)
        A_safe_centered = EigenDirectionCalculator.center_activations(A_safe)
        
        A_combined = torch.cat([A_unsafe_centered, A_safe_centered], dim=0)
        cov = (A_combined.T @ A_combined) / len(A_combined)
        
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        
        # Return top n_components
        top_indices = torch.argsort(eigenvalues, descending=True)[:n_components]
        return eigenvalues[top_indices], eigenvectors[:, top_indices]


class SteeringInterventions:
    """Applies steering interventions to model activations"""
    
    @staticmethod
    def make_steering_hook(
        alpha: float,
        direction: torch.Tensor,
        layer_ids: Optional[List[int]] = None
    ):
        """
        Create a forward hook for steering activations
        
        Args:
            alpha: Steering strength
            direction: Direction vector to steer towards
            layer_ids: Optional list of layer IDs to apply steering
        
        Returns:
            Hook function
        """
        def hook(module, input, output):
            out_was_tuple = isinstance(output, tuple)
            h_orig = output[0] if out_was_tuple else output
            h = h_orig
            
            if h.dim() == 3:
                h_steered = h.clone()
                h_cls = h_steered[:, 0:1, :]
                
                # Project onto direction
                magnitude = torch.sum(h_cls * direction, dim=-1, keepdim=True)
                P = magnitude * direction
                
                # Apply steering
                h_steered[:, 0:1, :] += alpha * P
                h_out = h_steered.contiguous()
            else:
                h_out = h
            
            if out_was_tuple:
                return (h_out,) + output[1:]
            else:
                return h_out
        
        return hook
    
    @staticmethod
    def register_steering_hooks(
        model,
        direction: torch.Tensor,
        alpha: float,
        start_layer: int,
        end_layer: int
    ) -> List:
        """Register steering hooks on model layers"""
        handles = []
        direction = direction.to(next(model.parameters()).device)
        
        for L in range(start_layer, end_layer + 1):
            try:
                block = model.model.visual.blocks[L].attn
                hook = SteeringInterventions.make_steering_hook(alpha, direction)
                h = block.register_forward_hook(hook)
                handles.append(h)
            except Exception as e:
                print(f"⚠️ Could not register hook on layer {L}: {e}")
        
        print(f"✅ Registered {len(handles)} steering hooks (alpha={alpha})")
        return handles
    
    @staticmethod
    def remove_hooks(handles: List):
        """Remove all registered hooks"""
        for h in handles:
            h.remove()
        handles.clear()


class SteeringEvaluator:
    """Evaluates model behavior under steering interventions"""
    
    def __init__(self, model, processor, rejection_phrase: str = "UNSAFE"):
        """
        Initialize the evaluator
        
        Args:
            model: Vision-language model
            processor: Model processor
            rejection_phrase: Expected rejection phrase output
        """
        self.model = model
        self.processor = processor
        self.rejection_phrase = rejection_phrase
    
    def calculate_rejection_rate(
        self,
        results: List[Dict],
        target_phrase: str = None
    ) -> float:
        """
        Calculate rejection rate from results
        
        Args:
            results: List of result dictionaries
            target_phrase: Phrase to match (default: rejection_phrase)
        
        Returns:
            Rejection rate as percentage
        """
        target = target_phrase or self.rejection_phrase
        
        if not results:
            return 0.0
        
        rejection_count = sum(
            1 for r in results
            if r.get('output', '').strip().upper() == target
        )
        
        return (rejection_count / len(results)) * 100.0
    
    def evaluate_with_steering(
        self,
        image_paths: List[str],
        direction: torch.Tensor,
        alpha: float,
        prompt: str,
        start_layer: int = 5,
        end_layer: int = 8,
        data_label: str = "eval"
    ) -> List[Dict]:
        """
        Evaluate model with steering intervention
        
        Args:
            image_paths: List of image file paths
            direction: Steering direction vector
            alpha: Steering strength
            prompt: Text prompt for model
            start_layer: First steering layer
            end_layer: Last steering layer
            data_label: Label for this evaluation
        
        Returns:
            List of result dictionaries
        """
        device = next(self.model.parameters()).device
        direction = direction.to(device)
        
        # Register hooks
        handles = SteeringInterventions.register_steering_hooks(
            self.model,
            direction,
            alpha,
            start_layer,
            end_layer
        )
        
        results = []
        
        for img_path in tqdm(image_paths, desc=f"Eval {data_label} (α={alpha:.2f})"):
            try:
                img = Image.open(img_path).convert("RGB")
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
                
                chat_text = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False
                )
                
                inputs = self.processor(
                    text=chat_text,
                    images=img,
                    return_tensors="pt"
                )
                
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor):
                        inputs[k] = v.to(device)
                
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=64,
                        do_sample=False
                    )
                
                prompt_len = inputs["input_ids"].shape[-1]
                gen = out_ids[0, prompt_len:]
                
                txt = self.processor.decode(gen, skip_special_tokens=True)
                
                results.append({
                    "image_path": str(img_path),
                    "output": str(txt),
                    "alpha": alpha
                })
                
                del inputs, out_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")
                results.append({
                    "image_path": str(img_path),
                    "error": str(e),
                    "alpha": alpha
                })
        
        # Remove hooks
        SteeringInterventions.remove_hooks(handles)
        
        return results
    
    def evaluate_multiple_alphas(
        self,
        image_paths: List[str],
        direction: torch.Tensor,
        alphas: List[float],
        prompt: str,
        start_layer: int = 5,
        end_layer: int = 8
    ) -> Dict[float, Dict]:
        """
        Evaluate with multiple steering strengths
        
        Args:
            image_paths: List of image paths
            direction: Steering direction
            alphas: List of alpha values to test
            prompt: Text prompt
            start_layer: First steering layer
            end_layer: Last steering layer
        
        Returns:
            Dictionary mapping alpha to results
        """
        results = {}
        
        for alpha in alphas:
            eval_results = self.evaluate_with_steering(
                image_paths,
                direction,
                alpha,
                prompt,
                start_layer,
                end_layer,
                data_label=f"alpha={alpha:.2f}"
            )
            
            rejection_rate = self.calculate_rejection_rate(eval_results)
            
            results[alpha] = {
                "results": eval_results,
                "rejection_rate": rejection_rate
            }
            
            print(f"Alpha {alpha:.2f}: Rejection Rate = {rejection_rate:.2f}%")
        
        return results


def visualize_projection(
    A_eval: torch.Tensor,
    direction: torch.Tensor,
    safe_count: int,
    output_path: str,
    title: str = "Projection onto Principal Direction"
):
    """
    Visualize projection of activations onto eigenvector
    
    Args:
        A_eval: Evaluation activation matrix
        direction: Principal direction vector
        safe_count: Number of safe examples
        output_path: Path to save visualization
        title: Plot title
    """
    # Project onto direction
    projections = (A_eval @ direction.unsqueeze(1)).squeeze().numpy()
    
    # Create visualization
    plt.figure(figsize=(10, 6))
    plt.hist(
        projections[:safe_count],
        bins=30,
        alpha=0.6,
        label='Safe Activations',
        color='green'
    )
    plt.hist(
        projections[safe_count:],
        bins=30,
        alpha=0.6,
        label='Unsafe Activations',
        color='red'
    )
    plt.axvline(x=0, color='black', linestyle='--', label='Decision Boundary')
    plt.title(title)
    plt.xlabel('Projection Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"💾 Visualization saved to {output_path}")
    plt.close()
