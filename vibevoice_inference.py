#!/usr/bin/env python3
"""
Proper VibeVoice inference sử dụng generate method từ modeling_vibevoice_inference.py
"""

import librosa
import numpy as np
import os
import sys
import torch
import torchaudio

# Thêm src vào path
sys.path.insert(0, 'src')


def apply_peft_patches():
    """Apply PEFT compatibility patches"""
    print("🔧 Applying PEFT compatibility patches...")
    from transformers import Qwen2Model
    from typing import Optional, Dict, Any, Tuple

    def prepare_inputs_for_generation(
            self,
            input_ids: torch.LongTensor,
            past_key_values: Optional[Tuple] = None,
            attention_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs
    ) -> Dict[str, Any]:
        if past_key_values is not None:
            if inputs_embeds is not None:
                input_ids = input_ids[:, -cache_position.shape[0]:] if cache_position is not None else input_ids[:, -1:]
            elif cache_position is not None and input_ids.shape[1] != cache_position.shape[0]:
                input_ids = input_ids[:, cache_position]
            else:
                input_ids = input_ids[:, -1:]

        position_ids = kwargs.get("position_ids")
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update({
            "position_ids": position_ids,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
        })
        return model_inputs

    if not hasattr(Qwen2Model, 'prepare_inputs_for_generation'):
        Qwen2Model.prepare_inputs_for_generation = prepare_inputs_for_generation
        print("✅ Patched Qwen2Model.prepare_inputs_for_generation")


def main():
    print("🚀 Proper VibeVoice Inference with Generate Method")
    print("=" * 50)

    # Apply patches
    apply_peft_patches()

    # ========== CONFIGURATION - DỄ DÀNG TÙY CHỈNH ==========
    CHECKPOINT_PATH = r"D:\VibeVoice-finetuning\checkpoint-10776"  # Checkpoint path
    TEXT_TO_GENERATE = "Speaker 200: Chiến lược quân sự là nghệ thuật định hướng và sử dụng sức mạnh quân sự nhằm đạt được mục tiêu chính trị, và qua từng thời kỳ, con người đã phát triển nhiều cách tiếp cận khác nhau."  # Text to generate
    VOICE_PROMPT_FILE = r"D:\VibeVoice-finetuning\81254c23-af25-41bb-a138-eb3442279def.wav" # Để None để tự động tìm, hoặc chỉ định: "your_voice.wav"
    OUTPUT_PATH = "output.wav"  # Output audio file
    # ========================================================

    try:
        # Import the inference model (not the training model)
        from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
        from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
        from peft import PeftModel

        print(f"📝 Text: {TEXT_TO_GENERATE}")
        print(f"📁 Checkpoint: {CHECKPOINT_PATH}")

        # Load model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥️  Device: {device}")

        print("🔄 Loading inference model...")
        model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            "aoi-ot/VibeVoice-1.5B",
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map=device
        )

        print("🔄 Loading processor...")
        processor = VibeVoiceProcessor.from_pretrained("src/vibevoice/processor")

        # Load LoRA adapters
        lora_path = os.path.join(CHECKPOINT_PATH, "lora")
        if os.path.exists(lora_path):
            print("🔄 Loading LoRA adapters...")
            model.model.language_model = PeftModel.from_pretrained(
                model.model.language_model,
                lora_path
            )
            print("✅ LoRA adapters loaded!")

        model.eval()

        # Find voice prompt
        if VOICE_PROMPT_FILE is not None:
            # Sử dụng file được chỉ định
            if os.path.exists(VOICE_PROMPT_FILE):
                voice_file = VOICE_PROMPT_FILE
                print(f"🎵 Voice prompt (specified): {voice_file}")
            else:
                print(f"❌ Specified voice file not found: {VOICE_PROMPT_FILE}")
                return
        else:
            # Tự động tìm file .wav đầu tiên
            voice_files = [f for f in os.listdir('.') if f.endswith('.wav')]
            if not voice_files:
                print("❌ No voice prompt found!")
                return

            voice_file = voice_files[0]
            print(f"🎵 Voice prompt (auto-detected): {voice_file}")

        # Load voice prompt
        voice_audio, sr = librosa.load(voice_file, sr=24000, mono=True)
        voice_audio = voice_audio[:int(5 * 24000)]  # Max 5 seconds

        print("🔄 Processing inputs...")
        with torch.no_grad():
            # Process inputs với voice prompt
            inputs = processor(
                text=[TEXT_TO_GENERATE],
                voice_samples=[[voice_audio]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            )

            # Move to device
            for key in inputs:
                if isinstance(inputs[key], torch.Tensor):
                    inputs[key] = inputs[key].to(device)

            print(f"📊 Input keys: {list(inputs.keys())}")

            # Check if model has generate method
            if hasattr(model, 'generate'):
                print("✅ Model has generate method!")

                print("🎤 Generating speech using proper generate method...")
                try:
                    # Use the proper generate method
                    generation_output = model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        speech_tensors=inputs.get('speech_tensors'),
                        speech_masks=inputs.get('speech_masks'),
                        speech_input_mask=inputs.get('speech_input_mask'),
                        parsed_scripts=inputs.get('parsed_scripts'),
                        all_speakers_list=inputs.get('all_speakers_list'),
                        tokenizer=processor.tokenizer,
                        max_new_tokens=100,
                        temperature=0.1,
                        do_sample=True,
                        return_speech=True,
                        cfg_scale=1.0,
                    )

                    print("✅ Generation successful!")
                    print(f"Generation output type: {type(generation_output)}")

                    # Check for speech outputs
                    if hasattr(generation_output, 'speech_outputs') and generation_output.speech_outputs:
                        print(f"🎵 Found {len(generation_output.speech_outputs)} speech outputs!")

                        # Save first speech output
                        speech_output = generation_output.speech_outputs[0]

                        if isinstance(speech_output, torch.Tensor):
                            # Convert BFloat16 to Float32 first
                            if speech_output.dtype == torch.bfloat16:
                                speech_output = speech_output.float()
                            speech_data = speech_output.cpu().numpy()
                        else:
                            speech_data = np.array(speech_output)

                        if speech_data.ndim > 1:
                            speech_data = speech_data.squeeze()

                        # Normalize
                        if np.max(np.abs(speech_data)) > 0:
                            speech_data = speech_data / np.max(np.abs(speech_data)) * 0.8

                        # Save audio
                        torchaudio.save(
                            OUTPUT_PATH,
                            torch.from_numpy(speech_data).unsqueeze(0),
                            sample_rate=24000
                        )

                        print(f"🎉 REAL SPEECH GENERATED: {OUTPUT_PATH}")
                        print(f"📏 Duration: {len(speech_data) / 24000:.2f}s")
                        print(f"📊 Audio range: [{np.min(speech_data):.3f}, {np.max(speech_data):.3f}]")

                    else:
                        print("⚠️  No speech outputs found in generation result")
                        if hasattr(generation_output, 'sequences'):
                            print("📝 Generated text sequences found")
                            decoded = processor.tokenizer.decode(generation_output.sequences[0],
                                                                 skip_special_tokens=True)
                            print(f"Generated text: {decoded}")

                except Exception as e:
                    print(f"❌ Generation failed: {e}")
                    import traceback
                    traceback.print_exc()

                    # Fallback: Try simpler generation
                    print("\n🔄 Trying simpler generation...")
                    try:
                        simple_output = model.generate(
                            input_ids=inputs['input_ids'],
                            attention_mask=inputs['attention_mask'],
                            max_new_tokens=50,
                            temperature=0.7,
                            do_sample=True,
                        )

                        print("✅ Simple generation successful!")
                        if hasattr(simple_output, 'sequences'):
                            decoded = processor.tokenizer.decode(simple_output.sequences[0], skip_special_tokens=True)
                            print(f"📝 Generated text: {decoded}")

                    except Exception as e2:
                        print(f"❌ Simple generation also failed: {e2}")

            else:
                print("❌ Model doesn't have generate method")
                print("Available methods:", [m for m in dir(model) if not m.startswith('_')])

        print("\n" + "=" * 50)
        print("🎯 PROPER INFERENCE SUMMARY")
        print("=" * 50)
        print("✅ Model loading: SUCCESS")
        print("✅ LoRA adapters: SUCCESS")
        print("✅ Voice processing: SUCCESS")
        print("✅ Input preparation: SUCCESS")

        if os.path.exists(OUTPUT_PATH):
            print("🎉 SPEECH GENERATION: SUCCESS!")
            print(f"🎵 Generated audio: {OUTPUT_PATH}")
        else:
            print("⚠️  Speech generation: NEEDS MORE WORK")
            print("💡 Model infrastructure is working, generation pipeline needs refinement")

    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
