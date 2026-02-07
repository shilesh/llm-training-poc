# Copilot Instructions - PAI3 POC Training

## 🎯 Project Overview
This is a proof-of-concept for fine-tuning Large Language Models on Kerala history using QLoRA technique. The project focuses on instruction-following tasks with historical facts about Kerala, India.

## 📝 Code Context & Guidelines

### Project Structure Understanding
- **Main Script**: `train.py` - QLoRA implementation for instruction-following
- **Data Format**: JSON with `instruction` and `response` fields
- **Output**: LoRA adapters saved to `models/kerala-lora-adapters/`
- **Containerized**: Uses Podman/Docker for reproducible training environment

### When Assisting with This Project

#### 🔍 **Code Analysis & Debugging**
- Focus on PyTorch, Transformers, and PEFT library patterns
- Pay attention to memory optimization (4-bit quantization, gradient checkpointing)
- Monitor for CUDA memory issues and suggest batch size adjustments
- Understand LoRA configuration parameters (rank, alpha, target modules)

#### 📊 **Data Handling**
- Training data is in instruction-response format for supervised fine-tuning
- Text formatting uses "### Instruction:" and "### Response:" structure
- Sequence length is capped at 512 tokens
- Dataset is small (5-10 samples) for POC purposes

#### 🛠 **Common Tasks & Solutions**

**Adding New Training Data:**
```json
{
  "instruction": "Question about Kerala history",
  "response": "Accurate historical response"
}
```

**Adjusting Training Parameters:**
- Reduce batch size if OOM errors occur
- Increase LoRA rank (r) for more complex adaptations
- Modify target_modules for different model architectures

**Memory Optimization:**
- Use gradient_accumulation_steps to simulate larger batches
- Enable gradient checkpointing for memory efficiency
- Consider reducing sequence length for memory-constrained environments

#### 🚨 **Common Issues & Fixes**

1. **CUDA Out of Memory**
   - Reduce `per_device_train_batch_size`
   - Increase `gradient_accumulation_steps`
   - Enable gradient checkpointing

2. **Tokenizer Issues**
   - Ensure pad_token is set (use eos_token if None)
   - Check for special token handling in instruction format

3. **LoRA Configuration**
   - Verify target_modules match the model architecture
   - Adjust rank (r) based on adaptation complexity needed

4. **Container Issues**
   - Ensure GPU access with `--device nvidia.com/gpu=all`
   - Check volume mounts for data and model directories

#### 💡 **Best Practices for This Project**

- **Small Dataset**: Use lower learning rates (2e-4) and more epochs
- **Instruction Format**: Maintain consistent "### Instruction:" / "### Response:" structure
- **Evaluation**: For POC, manual testing of generated responses is sufficient
- **Model Selection**: Llama-2-7b-hf is good balance of performance and resource usage

#### 🔧 **Development Workflow**

1. **Data Preparation**: Add entries to `training_data/kerala_history.json`
2. **Training**: Run `python train.py` or use container
3. **Testing**: Load adapters and test with new Kerala history questions
4. **Iteration**: Adjust LoRA config or add more diverse training examples

#### 📚 **Key Libraries & Documentation**
- **Transformers**: Hugging Face transformers library
- **PEFT**: Parameter-Efficient Fine-Tuning methods
- **TRL**: Transformer Reinforcement Learning (SFTTrainer)
- **Datasets**: Data loading and processing
- **PyTorch**: Core tensor operations and CUDA handling

#### 🎭 **Context for Kerala History**
- Focus on factual historical information
- Key topics: Chief Ministers, state formation (1956), freedom struggle, cultural heritage
- Maintain historical accuracy in training data
- Consider regional variations and multiple perspectives

## 🤖 AI Assistant Guidelines

When working with this project:
- Always consider memory constraints and GPU limitations
- Suggest incremental improvements rather than major architectural changes
- Provide specific parameter recommendations based on available resources
- Explain trade-offs between training quality and computational efficiency
- Reference specific line numbers when suggesting code modifications
- Consider both local development and containerized deployment scenarios