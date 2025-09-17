# 🎵 VibeVoice Fine-tuning cho Tiếng Việt

Fine-tune Microsoft VibeVoice model với dataset tiếng Việt sử dụng LoRA (Low-Rank Adaptation).

## ✨ Tính năng

- 🇻🇳 **Hỗ trợ tiếng Việt**: Fine-tune với dataset tiếng Việt
- 🚀 **LoRA Training**: Parameter-efficient fine-tuning
- 🎤 **Voice Cloning**: Clone giọng nói từ voice prompt
- 📊 **Easy Dataset Conversion**: Convert CSV sang format VibeVoice
- 🎯 **Simple Inference**: Script inference đơn giản và dễ tùy chỉnh

## 📋 Yêu cầu hệ thống

- **GPU**: NVIDIA GPU với ít nhất 16GB VRAM (VibeVoice-1.5B)
- **RAM**: Ít nhất 16GB
- **Storage**: 50GB+ dung lượng trống
- **Python**: 3.8+
- **CUDA**: 11.8+ hoặc 12.x

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/your-username/VibeVoice-finetuning.git
cd VibeVoice-finetuning
```

### 2. Cài đặt dependencies

```bash
pip install -e .
pip uninstall -y transformers && pip install transformers==4.51.3
```

### 3. (Tùy chọn) Cài đặt Wandb để tracking

```bash
wandb login
```

## 📊 Chuẩn bị Dataset

### Format CSV yêu cầu

Dataset CSV cần có 3 cột:
- `uuid`: ID duy nhất cho mỗi sample
- `sentence`: Nội dung text tiếng Việt
- `voice_id`: ID của speaker (để nhóm theo giọng)

```csv
uuid,sentence,voice_id
sample_001,Xin chào các bạn,speaker_01
sample_002,Hôm nay trời đẹp quá,speaker_01
sample_003,Tôi yêu Việt Nam,speaker_02
```

### Audio files

- **Format**: WAV, 24kHz, mono
- **Đặt tên**: `{uuid}.wav` (trùng với uuid trong CSV)
- **Độ dài**: 1-10 giây mỗi file
- **Chất lượng**: Rõ ràng, ít noise

### Convert dataset

```bash
python convert_csv_to_jsonl.py
```

Script sẽ:
- Convert CSV sang JSONL format
- Tự động map voice_id thành Speaker numbers
- Tạo train/validation split (90/10)
- Validate audio files

## 🏋️ Training

### Lệnh training cơ bản (VibeVoice-1.5B)

```bash
python -m src.finetune_vibevoice_lora \
--model_name_or_path aoi-ot/VibeVoice-1.5B \
--processor_name_or_path src/vibevoice/processor \
--train_jsonl train_dataset.jsonl \
--validation_jsonl train_dataset_validation.jsonl \
--text_column_name text \
--audio_column_name audio \
--output_dir output_vibevoice_lora \
--per_device_train_batch_size 4 \
--gradient_accumulation_steps 8 \
--learning_rate 2.5e-5 \
--num_train_epochs 3 \
--logging_steps 10 \
--save_steps 100 \
--eval_steps 100 \
--report_to wandb \
--remove_unused_columns False \
--bf16 True \
--do_train \
--gradient_clipping \
--gradient_checkpointing False \
--ddpm_batch_mul 4 \
--diffusion_loss_weight 1.4 \
--train_diffusion_head True \
--ce_loss_weight 0.04 \
--voice_prompt_drop_rate 0.2 \
--lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
--lr_scheduler_type cosine \
--warmup_ratio 0.03 \
--max_grad_norm 0.8
```
  
### Tùy chỉnh training parameters

**Batch size & Memory:**
- `--per_device_train_batch_size`: Giảm xuống 2-4 nếu thiếu VRAM
- `--gradient_accumulation_steps`: Tăng lên để bù batch size nhỏ
- `--gradient_checkpointing True`: Tiết kiệm VRAM

**Learning rate:**
- `--learning_rate 2.5e-5`: Tốt cho hầu hết trường hợp
- `--warmup_ratio 0.03`: Warmup 3% tổng steps

**LoRA settings:**
- `--lora_target_modules`: Modules áp dụng LoRA
- Có thể thêm `--lora_r 16 --lora_alpha 64` để tăng capacity

## 🎯 Inference

### Chạy inference đơn giản

```bash
python vibevoice_inference.py
```

### Tùy chỉnh inference

Sửa phần CONFIGURATION trong `vibevoice_inference.py`:

```python
# ========== CONFIGURATION - DỄ DÀNG TÙY CHỈNH ==========
CHECKPOINT_PATH = "output_vibevoice_lora/checkpoint-300"  # Checkpoint path
TEXT_TO_GENERATE = "Speaker 0: Xin chào, tôi là AI tiếng Việt."  # Text to generate
VOICE_PROMPT_FILE = None  # Để None để tự động tìm, hoặc chỉ định: "your_voice.wav"
OUTPUT_PATH = "generated_speech.wav"  # Output audio file
# ========================================================
```

### Kết quả

- **Input**: Text tiếng Việt với format "Speaker 0: nội dung"
- **Output**: File audio WAV 24kHz
- **Voice style**: Từ voice prompt được chỉ định

## 📁 Cấu trúc thư mục

```
VibeVoice-finetuning/
├── src/                          # Source code VibeVoice
├── convert_csv_to_jsonl.py       # Tool convert dataset
├── vibevoice_inference.py        # Script inference chính
├── 000cd237-cb37-4599-a1a0-780bdec3abed.wav  # Voice prompt mẫu
├── output_vibevoice_lora/        # Checkpoints (tạo sau khi train)
└── README.md                     # File này
```

## 🔧 Troubleshooting

### Lỗi VRAM không đủ
- Giảm `per_device_train_batch_size` xuống 2 hoặc 1
- Bật `gradient_checkpointing True`
- Giảm `ddpm_batch_mul` xuống 2

### Lỗi Transformers version
```bash
pip uninstall -y transformers && pip install transformers==4.51.3
```

### Lỗi audio format
- Đảm bảo audio là WAV, 24kHz, mono
- Kiểm tra tên file audio trùng với uuid trong CSV

### Model không generate speech
- Kiểm tra checkpoint path đúng
- Đảm bảo có voice prompt file
- Text phải có format "Speaker 0: nội dung"

## 🎉 Kết quả mong đợi

Sau khi training thành công:
- Model có thể generate speech tiếng Việt từ text
- Giọng nói được clone từ voice prompt
- Chất lượng audio tốt với pronunciation chính xác
- Hỗ trợ câu dài và phức tạp

## 📚 Tài liệu tham khảo

- [VibeVoice Original](https://github.com/microsoft/VibeVoice)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Transformers Documentation](https://huggingface.co/docs/transformers)




