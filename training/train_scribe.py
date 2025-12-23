from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# 1. Load Model with 4-bit Quantization
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 4096, # High seq length for long consultations
    load_in_4bit = True,
)

# 2. Configure LoRA (Fine-Tuning "Layers")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
)

# 3. Prompt Template for Medical Scribing
prompt_style = """System: You are a professional medical scribe. Summarize the following doctor-patient conversation into a structured SOAP note.

### Transcript:
{}

### SOAP Note:
{}"""

def formatting_prompts_func(examples):
    transcripts = examples["transcript"]
    soap_notes  = examples["soap_note"]
    texts = []
    for transcript, note in zip(transcripts, soap_notes):
        text = prompt_style.format(transcript, note)
        texts.append(text)
    return { "text" : texts, }

# 4. Load Dataset
# Note: Use HIPAA-compliant/anonymized datasets like MTSamples
dataset = load_dataset("json", data_files="data/formatted/clinical_pairs.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 5. SFT Trainer
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 4096,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 100, 
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_is_bf16_supported(),
        logging_steps = 1,
        output_dir = "models/medical-scribe-v1",
    ),
)

trainer.train()