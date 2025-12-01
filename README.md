# 🧠 Competitive Code Reasoning with LoRA (Qwen2.5-Coder)

> 🇹🇷 **Türkçe** | 🇬🇧 [English version below](#-english)

## Proje Hakkında ve Motivasyon
Bu proje, **Qwen/Qwen2.5-Coder-1.5B-Instruct** temel modeli üzerinde **LoRA (Low-Rank Adaptation)** tekniği uygulayarak rekabetçi algoritma/kodlama problemlerindeki akıl yürütme (*Competitive Code Reasoning*) yeteneğini geliştirmek için hazırlandı.

Hazır büyük modelleri doğrudan kullanmak yerine, **8 GB VRAM'e sahip bir RTX 5060** üzerinde kısıtlı donanım kaynaklarını optimize ederek (bfloat16, gradient checkpointing, gradient accumulation) iki farklı veri setiyle (**DEEP** ve **DIVERSE**) uçtan uca eğitim, sabit seed ile adil checkpoint kıyaslaması ve Hugging Face yayını süreçlerini birebir deneyimlemek amaçlandı.

### Teknik Detaylar ve Kazanımlar
* **VRAM Optimizasyonu:** 8 GB VRAM sınırında çalışabilmek için `bfloat16`, `gradient_checkpointing_enable()`, Flash Attention 2 uyumsuzluğu yerine **PyTorch SDPA** ve `batch_size=1` + `gradient_accumulation_steps=16` (etkin batch size 16) kombinasyonu kullanıldı.
* **Overfitting Tespiti ve Checkpoint Seçimi:** Eğitim sonrası yalnızca son adımı almak yerine, aynı test sorularını sabit `seed=42` ile seçen [evalconstant.py](Scripts/evalconstant.py) ile ara checkpoint'ler kıyaslandı:
  * **DEEP (`Naholav/CodeGen-Deep-5K`):** 846. adımdaki final model (`deep_final_model`) seçildi.
  * **DIVERSE (`Naholav/CodeGen-Diverse-5K`):** Son adımlarda aşırı ezberleme (*overfitting*) gözlemlendiği için daha tutarlı çözümler üreten **`checkpoint-800`** seçildi.

### 🚀 Modeller (Hugging Face)
| Model Adı | Veri Seti | Seçilen Checkpoint | Link |
| :--- | :--- | :--- | :--- |
| **Qwen-Deep-LoRA** | `DEEP` | `deep_final_model` (Step 846) | [Hugging Face](https://huggingface.co/muzaffermut/Qwen2.5-Coder-1.5B-Deep-LoRA) |
| **Qwen-Diverse-LoRA** | `DIVERSE` | `checkpoint-800` | [Hugging Face](https://huggingface.co/muzaffermut/Qwen2.5-Coder-1.5B-Diverse-LoRA) |

### 📂 Proje Yapısı
```text
Lora_Project_Competitive_Code/
├── Scripts/
│   ├── download.py        # Base model indirme
│   ├── run.py             # Base model inference testi
│   ├── train.py           # LoRA eğitim scripti
│   ├── eval.py            # Rastgele test değerlendirmesi
│   ├── evalconstant.py    # Sabit seed (42) ile checkpoint kıyaslama
│   └── upload.py          # Hugging Face yükleme scripti
├── outputs/               # Eğitim logları ve checkpoint çıktıları
├── project_report.md      # Detaylı teknik rapor
├── requirements.txt       # Python bağımlılıkları
├── LICENSE
└── README.md
```

### 🛠️ Kurulum ve Kullanım

```bash
git clone https://github.com/MuzafferMut/Lora_Project_Competitive_Code.git
cd Lora_Project_Competitive_Code
pip install -r requirements.txt
```

**Eğitim:**
```bash
python Scripts/train.py --dataset DEEP
# veya
python Scripts/train.py --dataset DIVERSE
```
*Parametreler: `epochs=3`, `lr=2e-4` (cosine), `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`.*

**Değerlendirme (Sabit Seed):**
```bash
python Scripts/evalconstant.py --dataset DIVERSE --checkpoint outputs/diverse_model_checkpoints/checkpoint-800
```

Detaylı hyperparameter ve analiz notları için [project_report.md](project_report.md) dosyasına göz atabilirsiniz.

---

## 🇬🇧 English

### About the Project & Motivation
This project fine-tunes **Qwen/Qwen2.5-Coder-1.5B-Instruct** using **LoRA (Low-Rank Adaptation)** to improve its competitive code reasoning capabilities across two distinct datasets: **DEEP** (`Naholav/CodeGen-Deep-5K`) and **DIVERSE** (`Naholav/CodeGen-Diverse-5K`).

Beyond training a model, the core goal was hands-on experience with **memory-constrained LLM fine-tuning on an 8 GB VRAM GPU (RTX 5060)** and evaluating checkpoints objectively rather than blindly picking the final training step.

### Technical Highlights & Findings
* **Hardware & Memory Optimization:** Configured `bfloat16`, `gradient_checkpointing_enable()`, PyTorch SDPA (in place of Flash Attention 2), and `per_device_train_batch_size=1` with `gradient_accumulation_steps=16` (effective batch size 16).
* **Fair Checkpoint Comparison (`seed=42`):** Using [evalconstant.py](Scripts/evalconstant.py) to test checkpoints on identical held-out problems revealed clear differences:
  * **DEEP:** `deep_final_model` (step 846) performed consistently and was selected.
  * **DIVERSE:** Later steps showed overfitting on complex reasoning tasks, so **`checkpoint-800`** was selected for producing cleaner and more accurate code.

### Quick Start
```bash
git clone https://github.com/MuzafferMut/Lora_Project_Competitive_Code.git
cd Lora_Project_Competitive_Code
pip install -r requirements.txt

# Train
python Scripts/train.py --dataset DEEP

# Evaluate
python Scripts/evalconstant.py --dataset DIVERSE --checkpoint outputs/diverse_model_checkpoints/checkpoint-800
```

See [project_report.md](project_report.md) (in Turkish) for the full training log and hyperparameter breakdown.

---

## 📄 Lisans / License
Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır. / Licensed under the [MIT License](LICENSE).
