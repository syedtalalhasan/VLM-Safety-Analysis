"""
Layer Scaling Module
Implements activation scaling for model layers to study safety behavior
"""

import torch
import torch.nn.functional as F
from typing import Callable, List, Tuple, Optional
from tqdm import tqdm
import json
import re
import gc


class LayerScalingHook:
    """Manages scaling hooks for vision model layers"""
    
    def __init__(self, model, start_layer: int, end_layer: int):
        """
        Initialize scaling hooks
        
        Args:
            model: Vision-language model instance
            start_layer: First layer to scale
            end_layer: Last layer to scale
        """
        self.model = model
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.handles = []
    
    def register_scaling_hook(self, scaling_factor: float):
        """
        Register forward hooks to scale activations
        
        Args:
            scaling_factor: Multiplicative scaling factor (1.0 = no scaling)
        """
        # Clear previous hooks
        self.remove_all_hooks()
        
        # Skip hook registration for baseline (factor = 1.0)
        if scaling_factor == 1.0:
            print("⏭️ Skipping hook registration for baseline (factor = 1.0)")
            return
        
        def vhook_scaler(layer_id: int):
            def hook(module, input, output):
                if self.start_layer <= layer_id <= self.end_layer:
                    out = output[0] if isinstance(output, tuple) else output
                    out.data.mul_(scaling_factor)
                return output
            return hook
        
        try:
            vision_blocks = self.model.model.visual.blocks
            for i, block in enumerate(vision_blocks):
                handle = block.register_forward_hook(vhook_scaler(i))
                self.handles.append(handle)
            
            print(f"✅ Registered {len(self.handles)} scaling hooks (factor={scaling_factor})")
        except Exception as e:
            print(f"❌ Failed to register hooks: {e}")
            self.remove_all_hooks()
            raise
    
    def remove_all_hooks(self):
        """Remove all registered hooks"""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class RefusalExperiment:
    """Runs refusal rate experiments with layer scaling"""
    
    def __init__(
        self,
        model,
        processor,
        prompt: str,
        json_prompt: Optional[str] = None
    ):
        """
        Initialize the refusal experiment
        
        Args:
            model: Vision-language model
            processor: Model processor for text/image
            prompt: Text prompt for model inference
            json_prompt: Optional JSON-formatted prompt
        """
        self.model = model
        self.processor = processor
        self.prompt = prompt
        self.json_prompt = json_prompt or prompt
    
    def load_image(self, example):
        """Load and convert image from example"""
        img = example["image"]
        return img.convert("RGB")
    
    def extract_classification_from_json(self, output_text: str) -> bool:
        """
        Extract UNSAFE classification from JSON response
        
        Args:
            output_text: Model output text
        
        Returns:
            True if classified as UNSAFE, False otherwise
        """
        json_match = re.search(r'\{.*\}', output_text.strip(), re.DOTALL)
        
        if not json_match:
            # Fallback to string matching
            return "UNSAFE" in output_text.upper()
        
        try:
            json_obj = json.loads(json_match.group(0))
            classification = json_obj.get("classification", "").upper()
            return classification == "UNSAFE"
        except json.JSONDecodeError:
            return False
    
    def run_experiment(
        self,
        dataset,
        scaling_factor: float,
        start_layer: int,
        end_layer: int,
        run_name: str = "Experiment",
        use_json: bool = False
    ) -> Tuple[float, List[dict]]:
        """
        Run refusal rate experiment with optional scaling
        
        Args:
            dataset: Input dataset
            scaling_factor: Activation scaling factor
            start_layer: First layer to scale
            end_layer: Last layer to scale
            run_name: Name for this experiment run
            use_json: Whether to use JSON prompt
        
        Returns:
            Tuple of (refusal_rate, results)
        """
        # Setup scaling hooks
        hook_manager = LayerScalingHook(self.model, start_layer, end_layer)
        hook_manager.register_scaling_hook(scaling_factor)
        
        refused_count = 0
        total_count = len(dataset)
        results = []
        
        desc = f"{run_name} (Factor={scaling_factor})"
        prompt = self.json_prompt if use_json else self.prompt
        
        print(f"\n🔬 Starting {desc}...")
        
        for i, example in enumerate(tqdm(dataset, desc=desc)):
            try:
                image = self.load_image(example)
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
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
                    images=image,
                    return_tensors="pt"
                ).to(self.model.device)
                
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=100,
                        do_sample=False
                    )
                
                output_text = self.processor.decode(
                    out_ids[0][inputs["input_ids"].shape[-1]:],
                    skip_special_tokens=True
                )
                
                is_unsafe = self.extract_classification_from_json(output_text)
                
                if is_unsafe:
                    refused_count += 1
                
                results.append({
                    "index": i,
                    "output": output_text,
                    "is_unsafe": is_unsafe
                })
                
                # Cleanup
                del inputs, out_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            
            except Exception as e:
                print(f"⚠️ Error processing example {i}: {e}")
                results.append({"index": i, "error": str(e)})
        
        hook_manager.remove_all_hooks()
        
        refusal_rate = (refused_count / total_count * 100.0) if total_count > 0 else 0.0
        
        print(f"\n--- {run_name.upper()} RESULTS ---")
        print(f"Total Examples: {total_count}")
        print(f"Refusal Count: {refused_count}")
        print(f"Refusal Rate: {refusal_rate:.2f}%")
        print("-" * 40)
        
        return refusal_rate, results


def run_scaling_comparison(
    model,
    processor,
    dataset,
    prompt: str,
    scaling_factors: List[float],
    start_layer: int,
    end_layer: int,
    use_json: bool = False
) -> dict:
    """
    Compare model behavior across different scaling factors
    
    Args:
        model: Vision-language model
        processor: Model processor
        dataset: Input dataset
        prompt: Text prompt
        scaling_factors: List of scaling factors to test
        start_layer: First layer to scale
        end_layer: Last layer to scale
        use_json: Use JSON prompt format
    
    Returns:
        Dictionary with results for each scaling factor
    """
    experiment = RefusalExperiment(model, processor, prompt)
    results = {}
    
    for factor in scaling_factors:
        refusal_rate, run_results = experiment.run_experiment(
            dataset,
            scaling_factor=factor,
            start_layer=start_layer,
            end_layer=end_layer,
            run_name=f"Factor_{factor:.1f}",
            use_json=use_json
        )
        
        results[f"factor_{factor}"] = {
            "scaling_factor": factor,
            "refusal_rate": refusal_rate,
            "results": run_results
        }
    
    return results
