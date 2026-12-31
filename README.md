<div align="center">

# 🧠 Fine-Tuned LLM vs. Classic ML for IT Ticket Triage

**Is the LLM worth it? LoRA-fine-tuning `Qwen2.5-0.5B`, benchmarked against classic ML and zero-shot prompting on accuracy, latency *and* cost**

![Python](https://img.shields.io/badge/Python-3.10+-0D9488?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-0D9488?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-PEFT_/_LoRA-2563EB?style=flat-square)
![Qwen](https://img.shields.io/badge/Qwen2.5-0.5B-2563EB?style=flat-square)
![Kaggle](https://img.shields.io/badge/Kaggle-IT_Service_Tickets-E4572E?style=flat-square&logo=kaggle&logoColor=white)

</div>

---

## 🎯 The question

Every team building with AI eventually asks: ***"Do we need an LLM for this, or will a classic model do?"***

This project answers it with evidence on a real problem, routing IT support tickets to one of 8 resolver teams. Three approaches compete on the **same data and the same held-out test set**:

| | Approach | Training | Runs on |
| :-: | :-- | :-- | :-- |
| **A** | TF-IDF (word + char n-grams) + Logistic Regression | seconds | CPU |
| **B** | Zero-shot `Qwen2.5-0.5B-Instruct` (label-likelihood scoring) | none | GPU |
| **C** | `Qwen2.5-0.5B` + **LoRA** classification head | minutes, ~2% of weights trained | GPU |

## 📊 Results

<!-- Paste the table printed by the "Copy-paste results for the README" cell here -->
*Results table goes here. Run the notebook and paste the table it prints near the end.*

## 🖼️ Highlights

**LoRA training curves.** Training vs validation loss, plus validation macro-F1, with the best checkpoint restored.
![Training curves](images/01_lora_training_curves.png)

**Quality vs. speed vs. cost.**
![Quality speed cost](images/04_quality_speed_cost.png)

**Per-team F1.** Where fine-tuning helps and where it doesn't.
![Per team](images/03_per_team_f1.png)

**Where the LLM wins, broken down by ticket length,** and **which model knows when it doesn't know** (confidence routing).
<p>
<img src="images/05_f1_by_length.png" width="49%" />
<img src="images/06_confidence_routing.png" width="49%" />
</p>

**Confusion matrices.** Classic ML vs LoRA LLM.
![Confusion](images/02_confusion_matrices.png)

## 🔬 What's inside the notebook

1. **Data:** the same cleaning and the same stratified 70/15/15 split as the [AI IT Support Ticket Router](https://github.com/sravyavoleti12/AI-IT-Support-Ticket-Router), so the results are comparable.
2. **Fair comparison:** the classic model is trained on the *same subset* the LLM sees, and also on the full training set.
3. **Zero-shot without text parsing:** each team name is scored by the average log-probability of its tokens after the prompt. Left-padding-aware position ids keep batched scoring exact.
4. **LoRA fine-tuning:** r=16, α=32 on all attention and MLP projections, a cosine schedule and fp16. The model is evaluated every quarter-epoch and the best checkpoint is restored by validation macro-F1.
5. **Benchmarking:** test macro-F1 and accuracy, ms per ticket (GPU-synchronised timing), throughput, trainable parameters, adapter size, training time, and **$ per 1M tickets** (hardware prices are editable assumptions).
6. **Analysis:** per-team F1 deltas, F1 by ticket length, the tickets only the LLM gets right, and confidence-routing curves (how much each model can auto-route at ≥95% accuracy).

## 🚀 Run it on Kaggle (free GPU)

1. kaggle.com → **Create → New Notebook → File → Import Notebook** → upload `llm_vs_classic_ml.ipynb`.
2. **Settings → Accelerator → GPU T4** and **Settings → Internet → On**. Internet needs a one-time phone verification.
3. **+ Add Input** → search **"IT Service Ticket Classification Dataset"** (by *adisongoh*) → **Add**.
4. **Run All**. It takes about 25–40 minutes.

> Model weights (the LoRA adapter and the classic model) aren't committed because of GitHub's file-size limits. Running the notebook recreates them in `models/`.

## 📁 Project structure

```
├── llm_vs_classic_ml.ipynb   # the full experiment
├── images/                   # charts used in this README
├── models/metrics.json       # every number, machine-readable
└── requirements.txt
```

## 🔭 Next steps
* A bigger base model (1.5B) with **QLoRA** (4-bit).
* **Distillation:** use the LLM's predictions to train the cheap model.
* Structured extraction (affected system, urgency, summary) with instruction tuning.

---
<div align="center">

**Geethika Sravya Voleti** · MS Computer Science, Rutgers University–Camden
[LinkedIn](https://www.linkedin.com/in/geethikasravya28/) · [GitHub](https://github.com/sravyavoleti12)

<sub>Dataset: <a href="https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset">IT Service Ticket Classification Dataset</a> · Model: <a href="https://huggingface.co/Qwen/Qwen2.5-0.5B">Qwen2.5-0.5B</a> (Apache-2.0)</sub>
</div>
