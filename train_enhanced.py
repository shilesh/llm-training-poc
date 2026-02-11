#!/usr/bin/env python3
"""
Improved Kerala History Model Training Script
Enhanced parameters and better data formatting for improved performance.
"""

import os
import json
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, 
    TrainingArguments, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
from datasets import Dataset
import psutil

def check_authentication():
    """Check HuggingFace authentication"""
    try:
        from huggingface_hub import login, whoami
        
        # Try to get token from environment
        token = os.getenv('HUGGING_FACE_HUB_TOKEN') or os.getenv('HF_TOKEN')
        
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

def format_conversation_data(data):
    """Enhanced data formatting for better training"""
    formatted_data = []
    
    for item in data:
        instruction = item.get('instruction', '')
        response = item.get('output', '')
        
        # Create multiple training formats for better generalization
        formats = [
            # Format 1: Question-Answer format
            f"Question: {instruction}\nAnswer: {response}",
            
            # Format 2: Conversational format
            f"Human: {instruction}\nAssistant: {response}",
            
            # Format 3: Direct Kerala context
            f"Kerala History: {instruction}\nExplanation: {response}",
        ]
        
        for formatted_text in formats:
            formatted_data.append({"text": formatted_text})
    
    return formatted_data

def load_and_process_data():
    """Load and process the Kerala history dataset"""
    print("📚 Loading Kerala history dataset...")
    
    try:
        with open('./training_data/kerala_history.json', 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        print(f"   • Loaded {len(raw_data)} examples")
        
        # Enhanced data formatting
        formatted_data = format_conversation_data(raw_data)
        print(f"   • Created {len(formatted_data)} training samples (with augmentation)")
        
        # Create dataset
        dataset = Dataset.from_list(formatted_data)
        return dataset
        
    except FileNotFoundError:
        print("❌ Error: training_data/kerala_history.json not found!")
        raise
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON format - {e}")
        raise

def setup_model_and_tokenizer(model_name):
    """Setup model and tokenizer with better configuration"""
    print(f"🤖 Loading model: {model_name}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("   • Set pad_token = eos_token")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # Use float32 for CPU training
        device_map=None,  # Let trainer handle device placement
        trust_remote_code=True
    )
    
    # Resize token embeddings if needed
    model.resize_token_embeddings(len(tokenizer))
    
    return model, tokenizer

def create_enhanced_lora_config():
    """Create enhanced LoRA configuration for better performance"""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,  # Increased rank for better capacity
        lora_alpha=64,  # Increased alpha for stronger adaptation
        lora_dropout=0.1,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # Llama2-specific modules
        modules_to_save=None,
    )

def create_enhanced_training_args():
    """Create enhanced training arguments"""
    return TrainingArguments(
        output_dir="./models/kerala-llama2-enhanced",
        per_device_train_batch_size=1,  # Small batch for CPU
        gradient_accumulation_steps=4,  # Accumulate gradients for effective batch size of 4
        learning_rate=5e-4,  # Higher learning rate for better adaptation
        num_train_epochs=10,  # More epochs for better learning
        max_steps=-1,
        warmup_steps=10,  # Warmup for stable training
        logging_steps=5,
        save_strategy="epoch",
        save_steps=50,
        eval_strategy="no",  # Fixed parameter name
        load_best_model_at_end=False,
        push_to_hub=False,
        report_to=None,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        use_cpu=True,  # Force CPU usage
        fp16=False,  # Disable fp16 for CPU
        optim="adamw_torch",  # Use standard AdamW
        lr_scheduler_type="linear",
        weight_decay=0.01,
        max_grad_norm=1.0,
    )

def monitor_system_resources():
    """Monitor system resources during training"""
    memory = psutil.virtual_memory()
    cpu_percent = psutil.cpu_percent()
    
    print(f"💾 System Resources:")
    print(f"   • Memory: {memory.percent:.1f}% used ({memory.used / 1e9:.1f}GB / {memory.total / 1e9:.1f}GB)")
    print(f"   • CPU: {cpu_percent:.1f}% utilized")

def main():
    """Enhanced training pipeline"""
    print("🚀 Enhanced Kerala History Model Training")
    print("=" * 60)
    
    # Check authentication
    check_authentication()
    
    # Monitor resources
    monitor_system_resources()
    
    # Model selection with fallback
    model_options = [
        "meta-llama/Llama-2-7b-hf",    # Primary: Llama2 7B (requires HF authentication)
        "microsoft/DialoGPT-medium",   # Fallback: DialoGPT medium
        "microsoft/DialoGPT-small",    # Final fallback: DialoGPT small
    ]
    
    model, tokenizer = None, None
    for model_name in model_options:
        try:
            print(f"\n🔄 Attempting to load: {model_name}")
            model, tokenizer = setup_model_and_tokenizer(model_name)
            print(f"✅ Successfully loaded: {model_name}")
            break
        except Exception as e:
            print(f"❌ Failed to load {model_name}: {e}")
            continue
    
    if model is None:
        raise Exception("Failed to load any model!")
    
    # Load and process data
    dataset = load_and_process_data()
    
    # Setup enhanced LoRA
    lora_config = create_enhanced_lora_config()
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🎯 Training Parameters:")
    print(f"   • Trainable: {trainable_params:,}")
    print(f"   • Total: {total_params:,}")
    print(f"   • Percentage: {100 * trainable_params / total_params:.2f}%")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
        return_tensors="pt"
    )
    
    # Create enhanced training arguments
    training_args = create_enhanced_training_args()
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        dataset_text_field="text",
        max_seq_length=256,  # Reasonable sequence length
        packing=False,  # Don't pack sequences for clearer training
    )
    
    print(f"\n🎓 Starting enhanced training...")
    print(f"   • Epochs: {training_args.num_train_epochs}")
    print(f"   • Learning rate: {training_args.learning_rate}")
    print(f"   • LoRA rank: {lora_config.r}")
    
    # Train the model
    try:
        trainer.train()
        print("✅ Training completed successfully!")
        
        # Save the model
        print("💾 Saving enhanced model...")
        trainer.save_model()
        tokenizer.save_pretrained(training_args.output_dir)
        
        print(f"✅ Enhanced model saved to: {training_args.output_dir}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise
    
    print("\n🎯 Enhanced Training Complete!")
    print("=" * 60)
    print("Next steps:")
    print("1. Test with: python advanced_test.py")
    print("2. Compare with original model performance")
    print("3. If still unsatisfactory, consider:")
    print("   • Adding more training data")
    print("   • Using a larger base model")
    print("   • Increasing training epochs further")

if __name__ == "__main__":
    main()