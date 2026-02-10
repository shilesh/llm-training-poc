#!/usr/bin/env python3
"""
Advanced testing script for Kerala History Model
Tests different generation parameters and provides detailed analysis.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json
import time

def load_model():
    """Load the fine-tuned Kerala model"""
    print("🚀 Loading Kerala History Model (Advanced Testing)...")
    
    # Load base model and tokenizer
    base_model_name = "microsoft/DialoGPT-small"
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    
    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, "./models/kerala-lora")
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("✅ Advanced model loaded successfully!")
    return model, tokenizer

def test_generation_parameters(model, tokenizer, question, test_name):
    """Test different generation parameters"""
    print(f"\n{'='*60}")
    print(f"Testing: {test_name}")
    print(f"Question: {question}")
    print(f"{'='*60}")
    
    # Format input
    input_text = f"Question: {question}\nAnswer:"
    inputs = tokenizer.encode(input_text, return_tensors="pt")
    
    # Different parameter sets to test
    param_sets = [
        {
            "name": "Conservative",
            "params": {
                "max_new_tokens": 50,
                "temperature": 0.7,
                "top_p": 0.9,
                "do_sample": True,
                "pad_token_id": tokenizer.eos_token_id
            }
        },
        {
            "name": "Creative", 
            "params": {
                "max_new_tokens": 50,
                "temperature": 1.0,
                "top_p": 0.95,
                "do_sample": True,
                "pad_token_id": tokenizer.eos_token_id
            }
        },
        {
            "name": "Focused",
            "params": {
                "max_new_tokens": 50,
                "temperature": 0.3,
                "top_k": 20,
                "do_sample": True,
                "pad_token_id": tokenizer.eos_token_id
            }
        },
        {
            "name": "Greedy",
            "params": {
                "max_new_tokens": 50,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id
            }
        }
    ]
    
    for param_set in param_sets:
        print(f"\n{param_set['name']} Parameters:")
        try:
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    **param_set['params']
                )
            
            # Decode response
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the answer part
            if "Answer:" in response:
                answer = response.split("Answer:", 1)[1].strip()
            else:
                answer = response[len(input_text):].strip()
                
            print(f"Response: '{answer}'")
            
        except Exception as e:
            print(f"Error with {param_set['name']}: {e}")

def analyze_training_data():
    """Analyze the training data to understand model expectations"""
    print("\n" + "="*60)
    print("TRAINING DATA ANALYSIS")
    print("="*60)
    
    try:
        with open('./training_data/kerala_history.json', 'r') as f:
            data = json.load(f)
        
        print(f"📊 Dataset Statistics:")
        print(f"   • Total examples: {len(data)}")
        
        if data:
            # Analyze instruction types
            instructions = [item.get('instruction', '') for item in data]
            avg_instruction_length = sum(len(inst.split()) for inst in instructions) / len(instructions)
            
            # Analyze responses
            responses = [item.get('output', '') for item in data]
            avg_response_length = sum(len(resp.split()) for resp in responses) / len(responses)
            
            print(f"   • Average instruction length: {avg_instruction_length:.1f} words")
            print(f"   • Average response length: {avg_response_length:.1f} words")
            
            # Show sample training patterns
            print(f"\n📝 Sample Training Patterns:")
            for i, item in enumerate(data[:3]):
                print(f"\nExample {i+1}:")
                print(f"   Instruction: {item.get('instruction', 'N/A')[:100]}...")
                print(f"   Output: {item.get('output', 'N/A')[:100]}...")
                
    except Exception as e:
        print(f"Error analyzing training data: {e}")

def test_with_training_format(model, tokenizer):
    """Test using the exact format from training data"""
    print("\n" + "="*60)
    print("TRAINING FORMAT TESTING")
    print("="*60)
    
    # Test questions in the exact format used during training
    test_cases = [
        "Who was the first Chief Minister of Kerala?",
        "When was Kerala formed as a state?",
        "What is the capital city of Kerala?",
        "Tell me about Kerala's formation history."
    ]
    
    for question in test_cases:
        print(f"\n🔍 Testing: {question}")
        
        # Try different input formats
        formats = [
            f"Question: {question}\nAnswer:",
            f"### Instruction: {question}\n\n### Response:",
            f"{question}",
            f"Answer this question about Kerala: {question}"
        ]
        
        for i, format_text in enumerate(formats, 1):
            print(f"\n   Format {i}: {format_text}")
            
            try:
                inputs = tokenizer.encode(format_text, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = model.generate(
                        inputs,
                        max_new_tokens=30,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                answer = response[len(format_text):].strip()
                print(f"   Response: '{answer}'")
                
            except Exception as e:
                print(f"   Error: {e}")

def diagnose_model_state(model, tokenizer):
    """Diagnose model adapter state and configuration"""
    print("\n" + "="*60)
    print("MODEL DIAGNOSTICS")
    print("="*60)
    
    print(f"🔍 Model Information:")
    print(f"   • Model type: {type(model).__name__}")
    print(f"   • Base model: {model.base_model.model.__class__.__name__}")
    
    # Check if adapters are active
    if hasattr(model, 'active_adapters'):
        print(f"   • Active adapters: {model.active_adapters}")
    
    # Check adapter configuration
    if hasattr(model, 'peft_config'):
        config = list(model.peft_config.values())[0]
        print(f"   • LoRA rank: {config.r}")
        print(f"   • LoRA alpha: {config.lora_alpha}")
        print(f"   • Target modules: {config.target_modules}")
        print(f"   • Task type: {config.task_type}")
    
    # Test tokenizer capabilities
    print(f"\n🔤 Tokenizer Information:")
    print(f"   • Vocabulary size: {len(tokenizer)}")
    print(f"   • Max length: {tokenizer.model_max_length}")
    
    # Test a simple encoding
    test_text = "Who was the first Chief Minister of Kerala?"
    tokens = tokenizer.encode(test_text)
    print(f"   • Sample encoding length: {len(tokens)} tokens")
    print(f"   • Sample tokens: {tokens[:10]}...")

def main():
    """Run comprehensive advanced testing"""
    print("🧪 Advanced Kerala Model Testing Suite")
    print("="*60)
    
    # Load model
    model, tokenizer = load_model()
    
    # Run diagnostics
    diagnose_model_state(model, tokenizer)
    
    # Analyze training data
    analyze_training_data()
    
    # Test key questions with different parameters
    key_questions = [
        ("Who was the first Chief Minister of Kerala?", "First CM Question"),
        ("When was Kerala formed as a state?", "State Formation Question"),
        ("What is the capital of Kerala?", "Capital Question")
    ]
    
    for question, test_name in key_questions:
        test_generation_parameters(model, tokenizer, question, test_name)
    
    # Test with training format
    test_with_training_format(model, tokenizer)
    
    print("\n" + "="*60)
    print("🎯 RECOMMENDATIONS")
    print("="*60)
    print("1. The model needs more training epochs (try 5-10)")
    print("2. Add more diverse Kerala training data")
    print("3. Consider using a larger base model")
    print("4. Increase LoRA rank (try 16 or 32)")
    print("5. Use a higher learning rate for better adaptation")
    print("6. Try different prompt formats during training")

if __name__ == "__main__":
    main()