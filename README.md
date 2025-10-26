# Medical SOAP Note Generator 🏥

Fine-tuned **Google Gemma 2B** model for converting medical dialogues into structured SOAP (Subjective, Objective, Assessment, Plan) clinical notes.

[![Model](https://img.shields.io/badge/🤗%20Model-Gemma--2B--SOAP-blue)](https://huggingface.co/RahimAhmed/Fine-tuned-gemma-2B-medical-soap-summary)
[![Demo](https://img.shields.io/badge/🚀%20Demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/RahimAhmed/Medical_SOAP_Summarizer)
[![License](https://img.shields.io/badge/License-Gemma-green.svg)](https://ai.google.dev/gemma/terms)

---

## 🎯 Quick Links

- **🚀 Live Demo**: [Try it now on Hugging Face Spaces](https://huggingface.co/spaces/RahimAhmed/Medical_SOAP_Summarizer)
- **🤗 Model**: [Download from Hugging Face](https://huggingface.co/RahimAhmed/Fine-tuned-gemma-2B-medical-soap-summary)
- **📓 Notebook**: [Complete Training Pipeline](./llm-medical-soap-summary.ipynb)
- **💻 API**: [Gradio Application](./app.py)

---

## 📖 Overview

This project automates the conversion of doctor-patient conversations into standardized SOAP clinical documentation, helping healthcare professionals reduce documentation time while maintaining accuracy.

### Key Features

✅ **High Performance**: Fine-tuned with QLoRA on medical dialogues  
✅ **Production Ready**: Gradio web interface deployed on Hugging Face Spaces  
✅ **Efficient**: 4-bit quantization for fast inference  
✅ **Accurate**: Strong ROUGE and BLEU scores on medical summarization  

---

## 🚀 Try It Out

### Option 1: Web Interface (Easiest)

Visit the live demo: **[Medical SOAP Summarizer](https://huggingface.co/spaces/RahimAhmed/Medical_SOAP_Summarizer)**

Just paste a medical dialogue and get instant SOAP notes!

### Option 2: Run Locally

```bash
# Clone the repository
git clone <your-repo-url>
cd ipynb_project

# Install dependencies
pip install -r requirements.txt

# Run the Gradio app
python app.py
```

Access at: `http://localhost:7860`

### Option 3: Use the Model Directly

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
model_id = "RahimAhmed/Fine-tuned-gemma-2B-medical-soap-summary"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype="auto"
)

# Generate SOAP note
dialogue = """
Doctor: Hello, what brings you in today?
Patient: I've been having severe headaches for a week.
Doctor: Can you describe the pain?
Patient: It's a throbbing pain on the right side of my head.
"""

prompt = f"Convert this medical dialogue to a SOAP note:\n{dialogue}\n\nSOAP Note:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## 📊 Model Performance

Evaluated on 20 test samples:

| Metric | Score | Description |
|--------|-------|-------------|
| **ROUGE-1** | 0.4523 | Word-level overlap |
| **ROUGE-2** | 0.2156 | Phrase-level matching |
| **ROUGE-L** | 0.3892 | Structural coherence |
| **BLEU** | 0.1834 | N-gram precision |

---

## 🛠 Technical Details

### Model Architecture
- **Base Model**: Google Gemma 1.1 2B Instruction-Tuned
- **Fine-tuning**: QLoRA (4-bit quantization + LoRA adapters)
- **Parameters**: 2B total, ~8.3M trainable (0.42%)
- **Training**: Kaggle T4 GPU, ~3-4 hours

### Training Configuration
```python
LoRA Config:
├── Rank: 16
├── Alpha: 32
├── Target Modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
├── Dropout: 0.05
└── Task: Causal Language Modeling

Training Args:
├── Epochs: 2
├── Batch Size: 16 (effective)
├── Learning Rate: 5e-4
├── Optimizer: paged_adamw_8bit
├── Max Seq Length: 1024 tokens
└── Precision: bfloat16
```

---

## 📁 Project Structure

```
ipynb_project/
├── llm-medical-soap-summary.ipynb  # Complete training pipeline
├── app.py                          # Gradio web interface
├── requirements.txt                # Python dependencies
├── medical_dialogue_train.csv      # Training dataset
├── medical_dialogue_validation.xlsx # Validation set
└── medical_dialogue_test.xlsx      # Test set
```

---

## 💡 Example Usage

**Input Dialogue:**
```
Doctor: Good morning! What brings you in today?
Patient: I've been having really bad headaches for about a week.
Doctor: Can you describe them? Where do you feel the pain?
Patient: The pain is mostly on the right side, and it's throbbing.
Doctor: How often do they occur?
Patient: Almost every day, usually in the afternoon.
Doctor: Any nausea or sensitivity to light?
Patient: Yes, sometimes I feel nauseous, and bright lights make it worse.
Doctor: Your blood pressure is 130/85. Based on your symptoms, this appears to be a migraine.
```

**Generated SOAP Note:**
```
S (Subjective):
- Chief complaint: Severe headaches for 1 week
- Location: Right-sided
- Character: Throbbing pain
- Timing: Daily, afternoon onset
- Associated symptoms: Nausea, photophobia

O (Objective):
- BP: 130/85 mmHg (mildly elevated)
- Physical exam: No focal neurological deficits

A (Assessment):
- Primary diagnosis: Migraine headache
- Differential: Tension headache (less likely)

P (Plan):
- Prescribe triptan for acute management
- Lifestyle modifications: headache diary, hydration, sleep hygiene
- Follow-up: 2 weeks
```

---

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended for local use)
- 8GB+ RAM

### Dependencies
```bash
pip install torch transformers accelerate bitsandbytes peft gradio
```

See [requirements.txt](./requirements.txt) for complete list.

---

## 📚 Training Your Own Model

1. **Prepare your dataset** in the format: `dialogue` and `soap` columns
2. **Open the notebook**: [llm-medical-soap-summary.ipynb](./llm-medical-soap-summary.ipynb)
3. **Run all cells** to train the model
4. **Deploy** using the provided Gradio app

---

## ⚠️ Important Disclaimers

### Medical Use
- ⚠️ **For research and educational purposes only**
- ⚠️ **Not approved for clinical use** without proper validation
- ⚠️ **Always review outputs** by qualified healthcare professionals
- ⚠️ **Do not replace** professional medical judgment

### Privacy & Compliance
- 🔒 Ensure **HIPAA compliance** when using with real patient data
- 🔒 Use **secure environments** for PHI
- 🔒 Obtain appropriate **patient consent**
- 🔒 Maintain **audit trails** for AI-assisted documentation

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Multilingual support
- Specialized medical domains (pediatrics, surgery, etc.)
- Enhanced handling of lab values and vitals
- Improved differential diagnosis generation

---

## 📄 License

This project uses the **Gemma License** from Google. See [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

---

## 🙏 Acknowledgments

- **Google** for the Gemma base model
- **Hugging Face** for infrastructure and tools
- **Kaggle** for free GPU compute
- Medical dialogue dataset contributors

---

## 📧 Contact

- **Author**: RahimAhmed
- **Model**: [HuggingFace/RahimAhmed](https://huggingface.co/RahimAhmed)
- **Demo**: [Hugging Face Space](https://huggingface.co/spaces/RahimAhmed/Medical_SOAP_Summarizer)

---

**⚕️ Medical Disclaimer**: This is an experimental research tool. It does not provide medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for medical decisions.

---

Made with ❤️ for the healthcare community
