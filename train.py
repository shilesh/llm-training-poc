# Minimal QLoRA training script for Kerala history (CPU-compatible)

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments,
    BitsAndBytesConfig
)
from datasets import load_dataset, Dataset
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model
import json
import psutil
import os
import gc
from huggingface_hub import login

# Authenticate with Hugging Face
print("Authenticating with Hugging Face...")
hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")
if hf_token:
    try:
        login(token=hf_token)
        print("✅ Successfully authenticated with Hugging Face")
    except Exception as e:
        print(f"❌ Authentication failed: {str(e)}")
        print("Proceeding without authentication...")
else:
    print("ℹ️  No Hugging Face token found. Using public model.")

def format_instruction_response(example):
    """Format instruction-response pairs for training"""
    instruction = example['instruction']
    response = example['response']
    
    # Create a conversational format
    formatted_text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    return {"text": formatted_text}

# 1. Load and process your JSON data
print("Loading training data...")
dataset = load_dataset('json', data_files='./training_data/kerala_history.json')

# Format the dataset for instruction following
print("Formatting dataset...")
formatted_dataset = dataset.map(format_instruction_response, remove_columns=['instruction', 'response'])

# 2. Load model and tokenizer (CPU-compatible setup)
print("Loading model and tokenizer...")
# Use a reliable, accessible model for this demo
model_name = "microsoft/DialoGPT-small"  # Fallback to a reliable model

# Use CPU-friendly settings
print(f"📋 Using model: {model_name} (CPU-optimized, no gating issues)")
print("💡 Note: DialoGPT-small is being used instead of Llama to avoid access restrictions")
print("   The training process and Kerala fine-tuning will work the same way!")
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model for CPU training
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,  # Use float32 for CPU
    device_map="cpu",           # Force CPU usage
    low_cpu_mem_usage=True
)

# 3. Configure LoRA for parameter-efficient training
print("Configuring LoRA...")

# Adjust LoRA config based on model type
if "llama" in model_name.lower():
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print("Using Llama-optimized LoRA configuration")
elif "dialogpt" in model_name.lower() or "gpt" in model_name.lower():
    target_modules = ["c_attn", "c_proj"]  # GPT-style attention modules
    print("Using GPT-style LoRA configuration")
else:
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]  # Generic transformer
    print("Using generic transformer LoRA configuration")

lora_config = LoraConfig(
    r=16,                          # LoRA rank
    lora_alpha=32,                 # LoRA alpha
    target_modules=target_modules, # Dynamically set based on model
    lora_dropout=0.1,              # Dropout
    bias="none",                  # Bias setting
    task_type="CAUSAL_LM"         # Task type
)

# Apply LoRA to the model
model = get_peft_model(model, lora_config)

print(f"Model loaded with CPU optimization!")

# 4. Training arguments (CPU-optimized for 10GB RAM)
print("Setting up training arguments...")
training_args = TrainingArguments(
    output_dir="./models/kerala-lora",
    num_train_epochs=2,            # Reduced epochs for memory
    per_device_train_batch_size=1, # Very small batch for 10GB RAM
    gradient_accumulation_steps=16, # Increased to simulate larger batch
    learning_rate=2e-4,
    fp16=False,                    # Disable fp16 for CPU
    logging_steps=5,               # Less frequent logging to save memory
    save_strategy="epoch",
    eval_strategy="no",            # Fixed parameter name - no validation set to save memory
    warmup_steps=5,                # Reduced warmup steps
    remove_unused_columns=False,
    report_to="none",              # Disable wandb/tensorboard
    dataloader_num_workers=0,      # Single thread for CPU
    max_grad_norm=1.0,            # Gradient clipping for stability
    dataloader_pin_memory=False,   # Disable pin memory to save RAM
    optim="adamw_torch",          # Use torch optimizer (less memory)
    save_total_limit=2,           # Keep only 2 model checkpoints
)

# 5. Train with memory monitoring
print("Starting training with memory constraints...")

# Simple SFTTrainer configuration without tokenizer parameter
trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_dataset['train'],  # Use formatted dataset
    args=training_args,
)

# Memory monitoring function
def print_memory_usage():
    import psutil
    import os
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Current memory usage: {memory_mb:.2f} MB")
    return memory_mb

print("Memory usage before training:")
print_memory_usage()

# Start training with memory checks
try:
    trainer.train()
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        print("Out of memory error detected. Try reducing batch size or sequence length.")
        print("Current memory usage:")
        print_memory_usage()
        raise
    else:
        raise

print("Memory usage after training:")
print_memory_usage()

# Save the final model
print("Saving model...")
trainer.save_model()
print("Training complete! Model saved to ./models/kerala-lora")

# Clear memory before testing
del trainer
gc.collect()

# Optional: Test the model with a sample prompt (memory-conscious)
print("\n--- Testing the trained model ---")
print("Memory usage before testing:")
print_memory_usage()

test_prompt = "### Instruction:\nTell me about Kerala.\n\n### Response:\n"
inputs = tokenizer(test_prompt, return_tensors="pt", max_length=64, truncation=True)

with torch.no_grad():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=50,          # Reduced tokens for memory
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=False             # Disable cache for memory savings
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)

print("\nFinal memory usage:")
print_memory_usage()