# PAI3 POC Training - Kerala History Fine-tuning

A proof-of-concept project for fine-tuning Large Language Models on Kerala history using QLoRA (Quantized Low-Rank Adaptation) technique.

## 📁 Directory Structure

```
PAI3-POC-TRAINING/
├── training_data/
│   └── kerala_history.json      # Training dataset with instruction-response pairs
├── models/                       # Output directory for trained models and adapters
│   ├── kerala-lora/             # Training checkpoints and logs
│   └── kerala-lora-adapters/    # Final LoRA adapter files
├── Dockerfile                    # Container definition for training environment
├── train.py                      # Main training script with QLoRA implementation
├── README.md                     # Project documentation (this file)
└── copilot-instructions.md       # AI assistant instructions and guidelines
```

## 🎯 File & Folder Purposes

### Core Files
- **`train.py`**: Main training script that implements QLoRA fine-tuning for instruction-following tasks
- **`Dockerfile`**: Containerized environment setup with all necessary dependencies
- **`README.md`**: Project documentation and usage instructions

### Data & Models
- **`training_data/`**: Contains training datasets in JSON format
  - `kerala_history.json`: Instruction-response pairs for Kerala history facts
- **`models/`**: Output directory for all training artifacts
  - `kerala-lora/`: Training checkpoints, logs, and intermediate saves
  - `kerala-lora-adapters/`: Final LoRA adapter weights and tokenizer files

### Documentation
- **`copilot-instructions.md`**: Guidelines for AI assistants working with this project

## 🚀 Quick Start

### Build Container
```bash
podman build -t llama-finetuner .
```

### Run Training
```bash
podman run -it --rm \
  --device nvidia.com/gpu=all \
  -v $(pwd)/training_data:/workspace/data \
  -v $(pwd)/models:/workspace/models \
  --memory=10g \
  llama-finetuner
```

### Local Development with Docker
```bash
# Build the container locally
docker build -t llama-finetuner .

# Run training with Docker
docker run -it --rm \
  --gpus all \
  -v $(pwd)/training_data:/workspace/data \
  -v $(pwd)/models:/workspace/models \
  --memory=10g \
  llama-finetuner

# For development/debugging (interactive shell)
docker run -it --rm \
  --gpus all \
  -v $(pwd):/workspace \
  --memory=10g \
  llama-finetuner bash
```

## 📊 Training Data Format

The training data follows an instruction-response format:
```json
[
  {
    "instruction": "Who was the first Chief Minister of Kerala?",
    "response": "E. M. S. Namboodiripad was the first Chief Minister of Kerala, serving from 1957 to 1959."
  }
]
```

## 🔧 Model Configuration

- **Base Model**: Llama-2-7b-hf (Meta's Llama 2)
  - 7b: It has 7 billion parameters
  - hf: This version is hosted on Hugging Face, pre-formatted for transformers library
- **Optimization**: Unsloth FastLanguageModel (2-5x faster training)
  - Advanced memory optimization and kernel fusion
  - Automatic gradient checkpointing and memory management
- **Technique**: QLoRA (4-bit quantization + LoRA)
  - 4-Bit Quantization: Compresses model weights from 16-bit to 4-bit
  - LoRA: Freezes base model, trains only small adapter weights
- **LoRA Configuration**:
  - **Rank**: 16 (determines adapter complexity)
  - **Alpha**: 16 (scaling factor for LoRA updates)
  - **Target Modules**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  - **Dropout**: 0 (optimized for Unsloth)
- **Training Parameters**:
  - **Batch Size**: 2 (processes 2 examples at a time)
  - **Sequence Length**: 512 tokens
  - **Learning Rate**: 2e-4
    Gradient Accumulation: Since a batch of 2 is very small and can lead to "shaky" learning, you likely have an accumulation step (e.g., 4 or 8). This waits until it has processed several small batches before actually updating the weights, simulating a larger, more stable batch size without crashing your GPU.
- **Sequence Length**: 512 tokens
- **Batch Size**: 2 (with gradient accumulation)


## � Key Libraries Used

- **Unsloth**: Ultra-fast QLoRA training (2-5x speed improvement)
- **Transformers**: Hugging Face transformers library  
- **TRL**: Transformer Reinforcement Learning (SFTTrainer)
- **Datasets**: Data loading and processing
- **PyTorch**: Core tensor operations and CUDA handling

## 🚀 Performance Benefits

**Unsloth Optimizations**:
- 2-5x faster training compared to standard PEFT
- Reduced memory usage through advanced kernel fusion
- Automatic gradient checkpointing
- Optimized for consumer and enterprise GPUs

## 📈 Expected Outputs

After successful training:
- LoRA adapter weights in `models/kerala-lora-adapters/`
- Training logs and checkpoints in `models/kerala-lora/`
- Tokenizer configuration files
- Significantly faster training completion (thanks to Unsloth)

## Run
- podman build -t pai3-training-cpu . 
- podman run --rm -v $(pwd):/workspace --memory=10g localhost/pai3-training-cpu python train.py