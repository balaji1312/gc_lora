#!/usr/bin/env python3

import os
import sys
import argparse
import torch
import evaluate
from transformers import WhisperProcessor, AutoConfig

sys.path.append(os.environ['rootdir']+'/src')
from data.whisper_loader import WhisperDataset 
from models.feature_extractor import WhisperFeatureExtractor
from models.modeling_whisper import WhisperForConditionalGeneration
from arguments import PEFTArguments

def main():
    parser = argparse.ArgumentParser(description="Decoding the evaluation data in the wav_scp file")
    parser.add_argument("--wav_scp", required=True, type=str)
    parser.add_argument("--trn_scp", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--processor", required=True, type=str)
    parser.add_argument("--result_ref_file", required=True, type=str)
    parser.add_argument("--result_hyp_file", required=True, type=str)
    parser.add_argument("--compute_wer", required=True, default=True, type=bool)
    parser.add_argument("--chunk_length", required=True, default=30, type=int)
        
    args = parser.parse_args()

    data_path = {"data": {"scp_path": args.wav_scp, "text_label": args.trn_scp}}
    dataset = WhisperDataset(data_path).data

    print("Loading Model....")
    cache_dir_processor = "cached_whisper_models/" if not os.path.exists(args.processor) else None
    cache_dir_model = "cached_whisper_models/" if not os.path.exists(args.model) else None 
    
    config = AutoConfig.from_pretrained(args.model, cache_dir=cache_dir_model)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.processor, cache_dir=cache_dir_processor) 
    processor = WhisperProcessor.from_pretrained(args.processor, cache_dir=cache_dir_processor)
    processor.current_processor = feature_extractor
    processor.feature_extractor = feature_extractor
    
    if hasattr(config, "peft_config"): 
        config.peft_config = PEFTArguments(**config.peft_config)
    
    model = WhisperForConditionalGeneration.from_pretrained(args.model, config=config, cache_dir=cache_dir_model, attn_implementation="eager").to("cuda")

    num_utt = 0
    if args.compute_wer:
        metric_wer = evaluate.load("wer")
        references = []
        transcriptions = []

    ref_writer = open(args.result_ref_file, 'w')
    hyp_writer = open(args.result_hyp_file, 'w')

    for testdata in dataset:
        num_utt += 1

        audio = testdata["audio"]

        try:
            # Accessing ["array"] triggers the actual decode. 
            # We catch errors here to prevent crashing on corrupt/empty files.
            audio_array = audio["array"]
            audio_duration = len(audio_array) / audio["sampling_rate"]
        except Exception as e:
            # Log the error to stderr so you know which file failed, but don't crash
            print(f"[Warning] Failed to decode audio for utt_id: {testdata.get('utt_id', 'unknown')}. "
                  f"Error: {str(e).splitlines()[0]}", file=sys.stderr)
            audio_duration = 0.0

        if audio_duration < 0.5:
            prediction = ""
        
        elif audio_duration > args.chunk_length:
            inputs = processor(audio["array"], return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True, 
                        sampling_rate=audio["sampling_rate"],) #use_vtlp=True,)
            inputs = inputs.to("cuda")
            with torch.no_grad():
                segments = model.generate(**inputs, return_timestamps=True)[0]

            sequence = []
            sequence.append(processor.decode(segments, skip_special_tokens=True))
            prediction = " ".join(sequence)
                
        else:
            inputs = processor(audio["array"], return_tensors="pt", sampling_rate=audio["sampling_rate"],) #use_vtlp=True,)
            input_features = inputs.input_features.to("cuda")
            with torch.no_grad():
                generated_ids = model.generate(inputs=input_features)

            prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        if testdata['sentence'].strip() == "<UNK>":
            reference = "<UNK>"
        else:
            reference = processor.tokenizer._normalize(testdata['sentence'])
        
        if prediction.strip() == "":
            prediction = "<UNK>"
        else:
            prediction = processor.tokenizer._normalize(prediction)

        if args.compute_wer and len(reference) > 0:
            references.append(reference)
            transcriptions.append(prediction)

        utt_id = testdata["utt_id"].replace('-', '_')
        ref_writer.write(reference.upper() + ' (' + utt_id + ')\n')
        hyp_writer.write(prediction.upper() + ' (' + utt_id + ')\n')

        if num_utt % 200 == 0:
            print("Processed {} utterances out of {}".format(num_utt, len(dataset)), flush=True)
    
    if args.compute_wer:
        wer = metric_wer.compute(references=references, predictions=transcriptions)
        print("Word Error Rate: {}".format(wer), flush=True)

    ref_writer.close()
    hyp_writer.close()
        
if __name__ == "__main__":
    main()
