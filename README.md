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
- LoRA adapter weights in `models/kerala-lora/`
- Training logs and checkpoints in `models/kerala-lora/`
- Tokenizer configuration files
- Significantly faster training completion (thanks to CPU optimization)

## 🧪 Testing the Trained Model

### Method 1: Basic Testing
```bash
# Run basic interactive testing session
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py
```

### Method 2: Advanced Testing & Diagnostics
```bash
# Run comprehensive testing with parameter analysis
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python advanced_test.py
```

**Advanced testing includes:**
- Test different generation parameters (temperature, top_p, etc.)
- Analyze your training data patterns
- Try various input formats
- Diagnose model configuration
- Provide improvement recommendations

### Method 3: Enhanced Training (If Performance is Poor)
If your model responses are not satisfactory, try enhanced training:

```bash
# Run enhanced training with better parameters
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python train_enhanced.py
```

**Enhanced training features:**
- Higher LoRA rank (32 vs 16) for better capacity
- More training epochs (10 vs 2)
- Data augmentation with multiple formats
- Improved learning rate scheduling
- Better gradient accumulation

### Method 4: Testing Different Generation Parameters
```bash
# Test specific aspects
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python -c "
from test_model import load_model, generate_response
model, tokenizer = load_model()

# Test with different parameters
questions = [
    'Who was the first Chief Minister of Kerala?',
    'When was Kerala state formed?',
    'What are the major rivers in Kerala?'
]

for q in questions:
    print(f'Q: {q}')
    # Conservative generation
    resp1 = generate_response(model, tokenizer, q, temperature=0.3)
    print(f'Conservative: {resp1}')
    
    # Creative generation  
    resp2 = generate_response(model, tokenizer, q, temperature=0.9)
    print(f'Creative: {resp2}')
    print()
"
```

### Performance Analysis

**Expected Results:**
- ✅ Basic model: May give generic responses initially
- 🎯 Enhanced model: Should show improved Kerala-specific knowledge
- 📊 Advanced testing: Provides detailed performance metrics

**Common Issues & Solutions:**
- **Generic responses**: Increase training epochs or use enhanced training
- **Empty responses**: Try different generation parameters
- **Off-topic responses**: Add more diverse training data
- **Inconsistent results**: Test with different temperature/sampling settings

### Method 5: Quick Command Line Test
```bash
# Test with single question
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# Load base model and LoRA adapter
model = AutoModelForCausalLM.from_pretrained('microsoft/DialoGPT-small')
tokenizer = AutoTokenizer.from_pretrained('microsoft/DialoGPT-small')
tokenizer.pad_token = tokenizer.eos_token
model = PeftModel.from_pretrained(model, './models/kerala-lora')

# Test Kerala knowledge
prompt = '### Instruction:\nTell me about Kerala.\n\n### Response:\n'
inputs = tokenizer(prompt, return_tensors='pt')
outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
"
```

### Method 2: Dedicated Test Script
```bash
# Run comprehensive tests
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py

# Interactive testing mode
podman run --rm -it \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py --interactive

# Custom parameters
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py --temperature 0.9 --max-tokens 200
```

### Method 3: Batch Testing with Custom Questions
Save your questions in `test_questions.txt`:
```
Who was the first Chief Minister of Kerala?
When was Kerala formed?
What is Kerala famous for?
```

Then run:
```bash
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load model
model = AutoModelForCausalLM.from_pretrained('microsoft/DialoGPT-small')
tokenizer = AutoTokenizer.from_pretrained('microsoft/DialoGPT-small')
tokenizer.pad_token = tokenizer.eos_token
model = PeftModel.from_pretrained(model, './models/kerala-lora')

# Test questions from file
with open('test_questions.txt', 'r') as f:
    for i, question in enumerate(f.readlines(), 1):
        question = question.strip()
        if question:
            prompt = f'### Instruction:\n{question}\n\n### Response:\n'
            inputs = tokenizer(prompt, return_tensors='pt')
            outputs = model.generate(**inputs, max_new_tokens=150, temperature=0.7)
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f'{i}. Q: {question}')
            print(f'   A: {response.split(\"### Response:\")[-1].strip()}')
            print()
"
```

## 🚀 Quick Start Commands

### 1. Setup Environment
```bash
# Copy the example and add your token
cp .env.example .env
# Edit .env and replace with your actual HF token: HUGGINGFACE_HUB_TOKEN=hf_your_token_here

# Build container
podman build --build-arg HUGGINGFACE_TOKEN=<your_hf_token_here> -t pai3-training-cpu .
```

### 2. Run Training
```bash
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python train.py
```

### 3. Test Authentication (Optional)
```bash
podman run --rm \
  --env-file .env \
  localhost/pai3-training-cpu \
  python -c "from huggingface_hub import login; import os; login(token=os.getenv('HUGGINGFACE_HUB_TOKEN')); print('✅ Authentication successful')"
```

### 4. Test Trained Model
```bash
# Quick test
podman run --rm \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py

# Interactive test
podman run --rm -it \
  -v $(pwd):/workspace \
  --env-file .env \
  --memory=10g \
  localhost/pai3-training-cpu python test_model.py --interactive
```