#!/usr/bin/env python3
"""
Simplified Enhanced Kerala History Model Training Script
Using standard Trainer instead of SFTTrainer for better compatibility.
"""

import os
import json
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, 
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import psutil

def check_authentication():
    """Check HuggingFace authentication"""
    try:
        from huggingface_hub import login, whoami
        
        # Try to get token from environment
        token = os.getenv('HUGGING_FACE_HUB_TOKEN') or os.getenv('HF_TOKEN')
        print(f"🔐 Checking Hugging Face authentication... {'Found token' if token else 'No token found'}")
        if token:
            login(token=token, add_to_git_credential=True)
            try:
                user_info = whoami()
                print(f"✅ Authenticated as: {user_info['name']}")
                return True
            except Exception as e:
                print(f"⚠️ Authentication warning: {e}")
                return False
        else:
            print("⚠️ No HF token found. Proceeding with public models only.")
            return False
            
    except Exception as e:
        print(f"⚠️ Authentication issue: {e}")
        return False

def format_training_data(data):
    """Format data for causal language modeling"""
    formatted_texts = []
    
    for item in data:
        instruction = item.get('instruction', '')
        response = item.get('output', '')
        
        # Create multiple training formats
        formats = [
            f"Question: {instruction}\nAnswer: {response}<|endoftext|>",
            f"Human: {instruction}\nAssistant: {response}<|endoftext|>", 
            f"{instruction}\n{response}<|endoftext|>",
        ]
        
        for text in formats:
            formatted_texts.append({"text": text})
    
    print(f"   • Created {len(formatted_texts)} training samples")
    return formatted_texts

def tokenize_function(examples, tokenizer):
    """Tokenize the examples"""
    return tokenizer(examples["text"], truncation=True, padding=False, max_length=256)

def load_and_process_data(tokenizer):
    """Load and process the Kerala history dataset"""
    print("📚 Loading Kerala history dataset...")
    
    with open('./training_data/kerala_history.json', 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    print(f"   • Loaded {len(raw_data)} examples")
    
    # Format data
    formatted_data = format_training_data(raw_data)
    
    # Create dataset
    dataset = Dataset.from_list(formatted_data)
    
    # Tokenize
    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer), 
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset

def setup_model_and_tokenizer():
    """Setup Llama-2-7b-hf model and tokenizer with memory optimization"""
    
    model_name = "meta-llama/Llama-2-7b-hf"
    print(f"🤖 Loading model: {model_name}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with aggressive memory optimization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Use half precision
        device_map={"": "cpu"},     # Force everything to CPU
        trust_remote_code=True,
        low_cpu_mem_usage=True,     # Use sequential loading
        offload_folder="./temp_offload",  # Disk offloading
        max_memory={0: "8GB", "cpu": "8GB"}  # Limit memory usage
    )
    
    # Target modules for Llama architecture
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    # Resize token embeddings
    model.resize_token_embeddings(len(tokenizer))
    
    print(f"✅ Successfully loaded: {model_name}")
    print(f"   • Model parameters: ~{model.num_parameters() / 1e6:.1f}M")
    print(f"   • Target modules: {target_modules}")
    
    return model, tokenizer, target_modules, model_name

def create_enhanced_lora_config(target_modules):
    """Create enhanced LoRA configuration"""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,  # Higher rank for better capacity
        lora_alpha=64,  # Higher alpha for stronger adaptation
        lora_dropout=0.1,
        bias="none",
        target_modules=target_modules,
        modules_to_save=None,
    )

def create_training_args(model_name):
    """Create training arguments"""
    # Create model-specific output directory
    if "Llama" in model_name:
        output_dir = "./models/kerala-llama2-enhanced"
    elif "medium" in model_name:
        output_dir = "./models/kerala-medium-enhanced"
    else:
        output_dir = "./models/kerala-small-enhanced"
        
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-4,
        num_train_epochs=10,
        warmup_steps=10,
        logging_steps=5,
        save_strategy="epoch",
        save_steps=50,
        eval_strategy="no",
        load_best_model_at_end=False,
        push_to_hub=False,
        report_to=[],  # Empty list instead of None
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        use_cpu=True,
        fp16=False,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        weight_decay=0.01,
        max_grad_norm=1.0,
    )

def main():
    """Simplified enhanced training pipeline"""
    print("🚀 Simplified Enhanced Kerala History Model Training")
    print("=" * 60)
    
    # Check authentication
    check_authentication()
    
    # Monitor resources
    memory = psutil.virtual_memory()
    print(f"💾 System Memory: {memory.percent:.1f}% used")
    
    # Setup model and tokenizer
    model, tokenizer, target_modules, model_name = setup_model_and_tokenizer()
    
    # Load and process data
    dataset = load_and_process_data(tokenizer)
    
    # Setup enhanced LoRA
    lora_config = create_enhanced_lora_config(target_modules)
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🎯 Training Parameters:")
    print(f"   • Trainable: {trainable_params:,}")
    print(f"   • Total: {total_params:,}")
    print(f"   • Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        return_tensors="pt",  
        pad_to_multiple_of=8,
    )
    
    # Create training arguments
    training_args = create_training_args(model_name)
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    print(f"\n🎓 Starting enhanced training...")
    print(f"   • Epochs: {training_args.num_train_epochs}")
    print(f"   • Learning rate: {training_args.learning_rate}")
    print(f"   • LoRA rank: {lora_config.r}")
    print(f"   • Training samples: {len(dataset)}")
    
    # Train the model
    try:
        trainer.train()
        print("✅ Enhanced training completed successfully!")
        
        # Save the model
        print("💾 Saving enhanced model...")
        trainer.save_model()
        tokenizer.save_pretrained(training_args.output_dir)
        
        print(f"✅ Enhanced model saved to: {training_args.output_dir}")
        
        # Test the model quickly
        print("\n🎯 Quick Test:")
        test_question = "Who was the first Chief Minister of Kerala?"
        prompt = f"Question: {test_question}\nAnswer:"
        
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        model.eval()
        
        with torch.no_grad():
            outputs = model.generate(
                inputs, 
                max_new_tokens=30,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response[len(prompt):].strip()
        
        print(f"Q: {test_question}")
        print(f"A: {answer}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise
    
    print("\n🎯 Enhanced Training Complete!")
    print("=" * 60)
    print("Next steps:")
    print("1. Test with: python test_model.py --model-path ./models/kerala-lora-enhanced")
    print("2. Compare with original model performance")

if __name__ == "__main__":
    main()