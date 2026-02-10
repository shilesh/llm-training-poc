#!/usr/bin/env python3
"""
Test script for Kerala History Fine-tuned Model
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import argparse

def load_model(model_path="./models/kerala-lora", base_model="microsoft/DialoGPT-small"):
    """Load the base model with trained LoRA adapter"""
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    
    print(f"Loading LoRA adapter from: {model_path}")
    model = PeftModel.from_pretrained(model, model_path)
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_tokens=150, temperature=0.7):
    """Generate response for a given prompt"""
    # Format prompt for instruction-following
    formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            top_p=0.9
        )
    
    # Decode and clean response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract just the response part after "### Response:"
    if "### Response:" in full_response:
        response = full_response.split("### Response:")[-1].strip()
    else:
        response = full_response
        
    return response

def test_kerala_questions(model, tokenizer):
    """Test with predefined Kerala history questions"""
    
    kerala_questions = [
        "Who was the first Chief Minister of Kerala?",
        "When was Kerala state formed?",
        "What is the capital of Kerala?", 
        "Tell me about Kerala's history.",
        "Who founded the Travancore kingdom?",
        "What are the main rivers in Kerala?",
        "Which spices is Kerala famous for?",
        "What is the literacy rate of Kerala?",
        "Tell me about Kerala's cultural traditions.",
        "What is unique about Kerala's geography?"
    ]
    
    print("🇮🇳 Testing Kerala History Knowledge:")
    print("=" * 60)
    
    for i, question in enumerate(kerala_questions, 1):
        print(f"\n{i}. Question: {question}")
        print("-" * 40)
        
        try:
            response = generate_response(model, tokenizer, question)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error generating response: {e}")
        
        print()

def interactive_mode(model, tokenizer):
    """Interactive testing mode"""
    print("\n🔍 Interactive Testing Mode")
    print("Ask questions about Kerala! (type 'quit' to exit)")
    print("=" * 50)
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
            
        if not question:
            continue
            
        try:
            response = generate_response(model, tokenizer, question)
            print(f"\nModel response: {response}")
        except Exception as e:
            print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Test Kerala History Fine-tuned Model")
    parser.add_argument("--model-path", default="./models/kerala-lora", 
                       help="Path to LoRA adapter model")
    parser.add_argument("--base-model", default="microsoft/DialoGPT-small",
                       help="Base model name")
    parser.add_argument("--interactive", "-i", action="store_true",
                       help="Run in interactive mode")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Generation temperature (0.1-1.0)")
    parser.add_argument("--max-tokens", type=int, default=150,
                       help="Maximum tokens to generate")
    
    args = parser.parse_args()
    
    print("🚀 Loading Kerala History Model...")
    try:
        model, tokenizer = load_model(args.model_path, args.base_model)
        print("✅ Model loaded successfully!")
        
        if args.interactive:
            interactive_mode(model, tokenizer)
        else:
            test_kerala_questions(model, tokenizer)
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())