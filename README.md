# GC-LoRA: Gated Convolutional LoRA for Parameter-Efficient Acoustic Adaptation

## Overview

This repository contains the code and models for our paper **"GC-LoRA: Gated Convolutional LoRA for Parameter-Efficient Acoustic Adaptation"**, accepted at Interspeech 2026.

GC-LoRA is a parameter-efficient adapter that embeds a Conformer-style gated convolutional module inside the low-rank bottleneck of a LoRA adapter, applied to the attention output projection (Wo) of a frozen Transformer encoder. This injects local acoustic context modeling without disrupting the pretrained global representations, while keeping a parameter footprint nearly identical to standard LoRA (~46% fewer trainable parameters than encoder LoRA). We evaluate GC-LoRA on a Whisper backbone across four acoustic distribution shifts: acoustically-degraded (AMI), bandlimited (Switchboard), dialectal (CORAAL), and child (MyST) speech.

## Folder Structure

Source code for training and decoding models can be found under `/src`:

- `models/peft.py` — LoRA, convolutional LoRA, and the proposed `GCLora` adapter
- `models/modeling_whisper.py` — Whisper implementation modified to inject PEFT adapters into the encoder/decoder attention layers
- `bin/train_asr.py` — training entry point
- `bin/decode_asr.py` — decoding and WER scoring entry point

`/egs` contains per-dataset recipes for MyST, AMI, CORAAL, and Switchboard. Each recipe contains a staged `run_whisper.sh`, the `path.sh`/`cmd.sh` environment files, and per-model-size training configs under `conf/`.

## Getting Started

1. **Install dependencies**

   ```bash
   pip install torch "transformers==4.48.3" datasets evaluate dataclasses-json
   ```

   Word Error Rate scoring with statistical significance testing uses the NIST SCTK toolkit (`sclite`); install it separately if you need significance tests.

2. **Prepare data.** Each recipe expects Kaldi-style `wav.scp` and `text` files (one `utt_id` per line) under `egs/<dataset>/data/{train,dev,test}/`.

3. **Configure training.** Edit the YAML config for the desired model size, e.g. `egs/MyST/conf/whisper_medium_train.yaml`. Set `peft_type: gclora` to use GC-LoRA (or `peft_type: lora` for the standard LoRA baseline), and adjust the `conformer_*` / `lora_*` hyperparameters and `peft_encoder_layers` as needed.

4. **Run.** From a recipe directory, edit the stage range in `run_whisper.sh` and run it. The script is staged as zero-shot decoding → fine-tuning → decoding the fine-tuned model:

   ```bash
   cd egs/MyST
   ./run_whisper.sh
   ```

## Trained Models

GC-LoRA fine-tuned Whisper models are released on the [Hugging Face Hub](https://huggingface.co/balaji1312). Each checkpoint bundles the frozen Whisper backbone with the trained GC-LoRA adapter and loads with the code in this repository (see `src/bin/decode_asr.py`).

### MyST (child speech) — across model sizes

|       Model       | MyST test WER |                             Hugging Face                              |
| :---------------: | :-----------: | :-------------------------------------------------------------------: |
|   Whisper tiny    |     15.7      |   [model](https://huggingface.co/balaji1312/whisper-tiny-myst-gclora)    |
|   Whisper base    |     12.2      |   [model](https://huggingface.co/balaji1312/whisper-base-myst-gclora)    |
|   Whisper small   |      9.6      |   [model](https://huggingface.co/balaji1312/whisper-small-myst-gclora)   |
|  Whisper medium   |      8.6      |  [model](https://huggingface.co/balaji1312/whisper-medium-myst-gclora)   |
| Whisper large-v3  |      8.7      | [model](https://huggingface.co/balaji1312/whisper-largev3-myst-gclora)  |

### Whisper-medium — across domains

|         Dataset          | test WER |                             Hugging Face                              |
| :----------------------: | :------: | :-------------------------------------------------------------------: |
|      AMI (degraded)      |   11.6   |   [model](https://huggingface.co/balaji1312/whisper-medium-ami-gclora)   |
| Switchboard (narrowband) |   6.3    |  [model](https://huggingface.co/balaji1312/whisper-medium-swbd-gclora)   |
|   CORAAL (dialectal)     |   9.9    | [model](https://huggingface.co/balaji1312/whisper-medium-coraal-gclora)  |

## Citation

If you use this code in your research, please cite it as follows:

```bibtex
@inproceedings{shankar2026gclora,
  author    = {Shankar, Natarajan Balaji and Wang, Zilai and Zhang, Kaiyuan and Shi, Mohan and Alwan, Abeer},
  title     = {{GC-LoRA}: Gated Convolutional {LoRA} for Parameter-Efficient Acoustic Adaptation},
  booktitle = {Interspeech 2026},
  year      = {2026},
}
```
