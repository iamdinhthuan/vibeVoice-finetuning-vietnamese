#!/usr/bin/env python3
"""
Script để chuyển đổi dataset CSV sang format JSONL cho VibeVoice training.

Dataset CSV format:
uuid,sentence,voice_id
cb594703-4c72-4924-a6c5-242ca1180357.wav,Quy trình lập pháp hiệu quả.,Russian_PessimisticGirl

Output JSONL format:
{"text": "Speaker 0: Quy trình lập pháp hiệu quả.", "audio": "/path/to/audio/cb594703-4c72-4924-a6c5-242ca1180357.wav"}
"""

import csv
import json
import os
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_csv_to_jsonl(
    csv_file: str,
    output_jsonl: str,
    audio_dir: str,
    voice_prompts_dir: Optional[str] = None,
    text_format: str = "speaker",  # "speaker" hoặc "plain"
    speaker_mapping: Optional[Dict[str, int]] = None,
    validation_split: float = 0.0
) -> None:
    """
    Chuyển đổi CSV dataset sang JSONL format cho VibeVoice.
    
    Args:
        csv_file: Đường dẫn tới file CSV
        output_jsonl: Đường dẫn output file JSONL
        audio_dir: Thư mục chứa audio files
        voice_prompts_dir: Thư mục chứa voice prompt files (optional)
        text_format: Format text output ("speaker" hoặc "plain")
        speaker_mapping: Mapping từ voice_id sang speaker number
        validation_split: Tỷ lệ tách validation set (0.0-1.0)
    """
    
    # Đọc CSV file
    data_rows = []
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data_rows.append(row)
    
    logger.info(f"Đã đọc {len(data_rows)} dòng từ {csv_file}")
    
    # Tạo speaker mapping nếu chưa có
    if speaker_mapping is None:
        unique_voices = list(set(row['voice_id'] for row in data_rows))
        speaker_mapping = {voice: i for i, voice in enumerate(unique_voices)}
        logger.info(f"Tạo speaker mapping: {speaker_mapping}")
    
    # Chuyển đổi data
    jsonl_data = []
    missing_audio_files = []
    
    for i, row in enumerate(data_rows):
        uuid = row['uuid']
        sentence = row['sentence'].strip()
        voice_id = row['voice_id']
        
        # Tạo đường dẫn audio file
        audio_path = os.path.join(audio_dir, uuid)
        
        # Kiểm tra file audio có tồn tại không
        if not os.path.exists(audio_path):
            missing_audio_files.append(audio_path)
            continue
        
        # Format text theo yêu cầu
        if text_format == "speaker":
            speaker_num = speaker_mapping.get(voice_id, 0)
            formatted_text = f"Speaker {speaker_num}: {sentence}"
        else:
            formatted_text = sentence
        
        # Tạo JSON object
        json_obj = {
            "text": formatted_text,
            "audio": os.path.abspath(audio_path)
        }
        
        # Thêm voice prompts nếu có
        if voice_prompts_dir:
            # Tìm voice prompt file (có thể có extension khác)
            prompt_base = os.path.splitext(uuid)[0]
            for ext in ['.wav', '.mp3', '.flac']:
                prompt_path = os.path.join(voice_prompts_dir, f"{prompt_base}{ext}")
                if os.path.exists(prompt_path):
                    json_obj["voice_prompts"] = os.path.abspath(prompt_path)
                    break
        
        jsonl_data.append(json_obj)
    
    if missing_audio_files:
        logger.warning(f"Không tìm thấy {len(missing_audio_files)} audio files:")
        for f in missing_audio_files[:10]:  # Chỉ hiển thị 10 file đầu
            logger.warning(f"  - {f}")
        if len(missing_audio_files) > 10:
            logger.warning(f"  ... và {len(missing_audio_files) - 10} files khác")
    
    logger.info(f"Đã chuyển đổi {len(jsonl_data)} samples thành công")
    
    # Tách validation set nếu cần
    if validation_split > 0:
        import random
        random.shuffle(jsonl_data)
        split_idx = int(len(jsonl_data) * validation_split)
        val_data = jsonl_data[:split_idx]
        train_data = jsonl_data[split_idx:]
        
        # Lưu validation set
        val_output = output_jsonl.replace('.jsonl', '_validation.jsonl')
        with open(val_output, 'w', encoding='utf-8') as f:
            for item in val_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        logger.info(f"Đã lưu {len(val_data)} validation samples vào {val_output}")
        
        # Cập nhật train data
        jsonl_data = train_data
        logger.info(f"Còn lại {len(train_data)} training samples")
    
    # Lưu JSONL file
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for item in jsonl_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    logger.info(f"Đã lưu JSONL dataset vào {output_jsonl}")

    # Lưu speaker mapping ra file
    if speaker_mapping:
        # Tạo mapping chi tiết với thống kê
        detailed_mapping = {}
        for voice_id, speaker_num in speaker_mapping.items():
            count = sum(1 for item in jsonl_data if f"Speaker {speaker_num}:" in item["text"])
            detailed_mapping[voice_id] = {
                "speaker_number": speaker_num,
                "sample_count": count,
                "speaker_label": f"Speaker {speaker_num}"
            }

        # Lưu mapping cơ bản
        mapping_file = output_jsonl.replace('.jsonl', '_speaker_mapping.json')
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(speaker_mapping, f, ensure_ascii=False, indent=2)
        logger.info(f"Đã lưu speaker mapping vào {mapping_file}")

        # Lưu mapping chi tiết
        detailed_file = output_jsonl.replace('.jsonl', '_speaker_details.json')
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_mapping, f, ensure_ascii=False, indent=2)
        logger.info(f"Đã lưu chi tiết speakers vào {detailed_file}")

    # In thống kê
    print("\n=== THỐNG KÊ DATASET ===")
    print(f"Tổng số samples: {len(jsonl_data)}")
    if speaker_mapping:
        print(f"Số speakers: {len(speaker_mapping)}")
        for voice_id, speaker_num in speaker_mapping.items():
            count = sum(1 for item in jsonl_data if f"Speaker {speaker_num}:" in item["text"])
            print(f"  - {voice_id} (Speaker {speaker_num}): {count} samples")
    
    # In ví dụ
    print("\n=== VÍ DỤ JSONL ===")
    for i, item in enumerate(jsonl_data[:3]):
        print(f"Sample {i+1}:")
        print(json.dumps(item, ensure_ascii=False, indent=2))
        print()


def main():
    parser = argparse.ArgumentParser(description="Chuyển đổi CSV dataset sang JSONL cho VibeVoice")
    
    parser.add_argument("--csv_file", required=True, help="Đường dẫn tới file CSV")
    parser.add_argument("--output_jsonl", required=True, help="Đường dẫn output file JSONL")
    parser.add_argument("--audio_dir", required=True, help="Thư mục chứa audio files")
    parser.add_argument("--voice_prompts_dir", help="Thư mục chứa voice prompt files (optional)")
    parser.add_argument("--text_format", choices=["speaker", "plain"], default="speaker",
                       help="Format text output (default: speaker)")
    parser.add_argument("--validation_split", type=float, default=0.0,
                       help="Tỷ lệ tách validation set (0.0-1.0)")
    
    args = parser.parse_args()
    
    convert_csv_to_jsonl(
        csv_file=args.csv_file,
        output_jsonl=args.output_jsonl,
        audio_dir=args.audio_dir,
        voice_prompts_dir=args.voice_prompts_dir,
        text_format=args.text_format,
        validation_split=args.validation_split
    )


if __name__ == "__main__":
    main()
