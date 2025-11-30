"""
Web-based demo application for screen summarization.

This app allows users to:
1. Upload mobile screenshots
2. Generate summaries using trained models
3. Compare results from different models
4. View inference time and confidence
"""

import gradio as gr
import torch
from PIL import Image
import numpy as np
from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_lstm import MobileNetLSTMModel
from models.efficientnet_transformer import EfficientNetTransformerModel
from data.dataset import load_vocabulary
from evaluation.metrics import tokens_to_text


class ScreenSummarizationDemo:
    """Demo application for screen summarization."""
    
    def __init__(self, model1_path=None, model2_path=None, vocab_path=None):
        """
        Initialize demo.
        
        Args:
            model1_path: Path to MobileNet-LSTM model
            model2_path: Path to EfficientNet-Transformer model
            vocab_path: Path to vocabulary file
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load vocabulary
        if vocab_path and Path(vocab_path).exists():
            self.vocab = load_vocabulary(vocab_path)
        else:
            self.vocab = None
            print("⚠️  Vocabulary not loaded. Using demo mode.")
        
        # Load models
        self.model1 = None
        self.model2 = None
        
        if model1_path and Path(model1_path).exists():
            try:
                self.model1, _ = MobileNetLSTMModel.load_checkpoint(model1_path, device=self.device)
                self.model1.eval()
                print(f"✓ Loaded Model 1: MobileNet-LSTM")
            except Exception as e:
                print(f"✗ Failed to load Model 1: {e}")
        
        if model2_path and Path(model2_path).exists():
            try:
                self.model2, _ = EfficientNetTransformerModel.load_checkpoint(model2_path, device=self.device)
                self.model2.eval()
                print(f"✓ Loaded Model 2: EfficientNet-Transformer")
            except Exception as e:
                print(f"✗ Failed to load Model 2: {e}")
    
    def preprocess_image(self, image):
        """
        Preprocess image for model input.
        
        Args:
            image: PIL Image or numpy array
        
        Returns:
            Preprocessed tensor [1, 3, 224, 224]
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Resize to 224x224
        image = image.resize((224, 224), Image.LANCZOS)
        
        # Convert to tensor and normalize
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_tensor = torch.FloatTensor(img_array).permute(2, 0, 1).unsqueeze(0)
        
        return img_tensor.to(self.device)
    
    def generate_summary(self, image, model_choice="Model 1: MobileNet-LSTM"):
        """
        Generate summary from image.
        
        Args:
            image: Input image
            model_choice: Which model to use
        
        Returns:
            Tuple of (summary_text, inference_time_ms, model_info)
        """
        if image is None:
            return "Please upload an image.", 0, ""
        
        # Select model
        if "Model 1" in model_choice:
            model = self.model1
            model_name = "MobileNet-LSTM"
        else:
            model = self.model2
            model_name = "EfficientNet-Transformer"
        
        if model is None:
            return f"{model_name} not loaded. Please train the model first.", 0, ""
        
        # Preprocess image
        img_tensor = self.preprocess_image(image)
        
        # Generate summary
        start_time = time.perf_counter()
        with torch.no_grad():
            generated_tokens = model.generate(img_tensor, max_length=50)
        end_time = time.perf_counter()
        
        inference_time_ms = (end_time - start_time) * 1000
        
        # Convert tokens to text
        if self.vocab:
            summary_text = tokens_to_text(generated_tokens[0], self.vocab['idx2word'])
        else:
            summary_text = "Demo mode: Model output tokens = " + str(generated_tokens[0].cpu().numpy()[:10])
        
        # Model info
        model_size = model.get_model_size_mb()
        model_info = f"""
**Model**: {model_name}
**Size**: {model_size:.2f} MB
**Inference Time**: {inference_time_ms:.2f} ms
**Parameters**: {model.count_parameters():,}
        """
        
        return summary_text, inference_time_ms, model_info
    
    def compare_models(self, image):
        """
        Compare both models on the same image.
        
        Args:
            image: Input image
        
        Returns:
            Tuple of results for both models
        """
        if image is None:
            return "Please upload an image.", "", "Please upload an image.", ""
        
        # Model 1
        summary1, time1, info1 = self.generate_summary(image, "Model 1: MobileNet-LSTM")
        
        # Model 2
        summary2, time2, info2 = self.generate_summary(image, "Model 2: EfficientNet-Transformer")
        
        return summary1, info1, summary2, info2


def create_demo_interface():
    """Create Gradio interface."""
    
    # Initialize demo (models will be loaded if available)
    demo = ScreenSummarizationDemo(
        model1_path="checkpoints/mobilenet_lstm_best.pt",
        model2_path="checkpoints/efficientnet_transformer_best.pt",
        vocab_path="datasets/processed/vocabulary.pkl"
    )
    
    with gr.Blocks(title="Screen Summarization Demo") as interface:
        # Header
        gr.Markdown("""
        # 📱 Mobile Screen Summarization
        Upload a mobile app screenshot to generate a natural language summary
        """)
        
        # Main tabs
        with gr.Tabs():
            # Single Model Tab
            with gr.Tab("Single Model"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(label="Upload Screenshot", type="pil")
                        model_selector = gr.Radio(
                            choices=["Model 1: MobileNet-LSTM", "Model 2: EfficientNet-Transformer"],
                            value="Model 1: MobileNet-LSTM",
                            label="Select Model"
                        )
                        generate_btn = gr.Button("Generate Summary", variant="primary")
                    
                    with gr.Column(scale=1):
                        summary_output = gr.Textbox(label="Generated Summary", lines=3)
                        inference_time = gr.Number(label="Inference Time (ms)", precision=2)
                        model_info = gr.Markdown(label="Model Information")
                
                generate_btn.click(
                    fn=demo.generate_summary,
                    inputs=[image_input, model_selector],
                    outputs=[summary_output, inference_time, model_info]
                )
            
            # Model Comparison Tab
            with gr.Tab("Compare Models"):
                with gr.Row():
                    with gr.Column(scale=1):
                        compare_image = gr.Image(label="Upload Screenshot", type="pil")
                        compare_btn = gr.Button("Compare Models", variant="primary")
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### Model 1: MobileNet-LSTM")
                        summary1_output = gr.Textbox(label="Summary", lines=3)
                        info1_output = gr.Markdown()
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### Model 2: EfficientNet-Transformer")
                        summary2_output = gr.Textbox(label="Summary", lines=3)
                        info2_output = gr.Markdown()
                
                compare_btn.click(
                    fn=demo.compare_models,
                    inputs=[compare_image],
                    outputs=[summary1_output, info1_output, summary2_output, info2_output]
                )
            
            # About Tab
            with gr.Tab("About"):
                gr.Markdown("""
                ## About This Project
                
                This demo showcases two deep learning models for mobile screen summarization:
                
                ### Model 1: MobileNetV3-Small + LSTM
                - Lightweight CNN encoder with LSTM decoder
                - Attention mechanism for focusing on relevant UI elements
                - Optimized for minimal size and fast inference
                
                ### Model 2: EfficientNet-Lite0 + Transformer
                - Modern efficient CNN encoder
                - Transformer decoder with positional encoding
                - Beam search for higher quality summaries
                
                ### KPI Requirements
                - **Model Size**: < 2MB
                - **Inference Time**: < 50ms
                - **Accuracy**: > 90%
                
                ### Dataset
                - **Screen2Words**: 112,085 human-annotated summaries
                - **Rico**: 22,417 unique UI screens from 9,300+ Android apps
                
                ### Technologies
                - PyTorch for deep learning
                - Gradio for web interface
                - NLTK for evaluation metrics
                
                ---
                
                **Note**: If models are not loaded, please train them first using:
                ```bash
                python training/train.py --model mobilenet_lstm
                python training/train.py --model efficientnet_transformer
                ```
                """)
        
        # Footer
        gr.Markdown("---\n*Built with PyTorch and Gradio*")
    
    return interface


def main():
    """Main function to launch demo."""
    print("=" * 60)
    print("Screen Summarization Demo")
    print("=" * 60)
    
    # Create and launch interface
    interface = create_demo_interface()
    
    print("\n🚀 Launching demo...")
    print("📱 Upload a mobile screenshot to generate summaries!")
    print("\nPress Ctrl+C to stop the server.\n")
    
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
