#!/usr/bin/env bash

# experiments for whisper model

export rootdir=$(realpath ../../)
export PATH=$PATH:/path/to/kaldi/tools/sctk/bin/:$rootdir/src/bin:

stage=0
end_stage=0

test_sets="dev test"
models=("tiny.en" "base.en" "small.en" "medium.en" "large-v3")

train_sets=("train")
dev_sets=("dev")

if [ $stage -le 1 ] && [ $end_stage -ge 1 ]; then
  # decode development and test sets with openai whisper models
  compute_wer=true     # in python code
  chunk_length=30
  expdir=exp/whisper_zero_shot

  for model in "${models[@]}"; do
    model_name=openai/whisper-$model
    echo "Evaluating Model: $model_name"

    for x in $test_sets; do 
      resultdir=$expdir/$model/${x}/
      [ ! -d "$resultdir" ] && mkdir -p "$resultdir"

      decode_asr.py \
        --wav_scp data/$x/wav.scp \
        --trn_scp data/$x/text \
        --model $model_name \
        --processor $model_name \
        --compute_wer $compute_wer \
        --result_ref_file $resultdir/ref.txt \
        --result_hyp_file $resultdir/hyp.txt \
        --chunk_length $chunk_length > $resultdir/decode.log 2>&1
    done
  done
  echo "[Stage 1] Evaluation of Whisper Models Finished."
fi

model_names="tiny base small medium largev3"

if [ $stage -le 2 ] && [ $end_stage -ge 2 ]; then
  # Finetuning Whisper Model
  for model in $model_names; do
    echo "Finetuning Model: $model"

    for i in "${!train_sets[@]}"; do
      train="${train_sets[$i]}"
      dev="${dev_sets[$i]}"
      echo "Processing train set: $train and dev set: $dev"

      exp_dir=exp/whisper_${model}_$train
      [ ! -d $exp_dir ] && mkdir -p $exp_dir

      train_config=conf/whisper_${model}_train.yaml

      torchrun --rdzv-endpoint=localhost:12945 --nproc_per_node=1 "$rootdir/src/bin/train_asr.py" "$train_config" > "$exp_dir/train.log" 2>&1
    done
  done
  echo "[Stage 2] Finetuning Whisper Models Finished."
fi

if [ $stage -le 3 ] && [ $end_stage -ge 3 ]; then
  # Evaluation of Finetuned Models
  for model in $model_names; do
    echo "Evaluating Model: $model"

    for i in "${!train_sets[@]}"; do
      train="${train_sets[$i]}"
      exp_dir=exp/whisper_${model}_$train/
      checkpoint="checkpoint-4000"

      compute_wer=true
      chunk_length=30

      for x in $test_sets; do 
        resultdir=$exp_dir/$checkpoint/${x}/
        [ ! -d "$resultdir" ] && mkdir -p "$resultdir"

        decode_asr.py \
          --wav_scp data/$x/wav.scp \
          --trn_scp data/$x/text \
          --model $exp_dir/$checkpoint \
          --processor $exp_dir \
          --compute_wer $compute_wer \
          --result_ref_file $resultdir/ref.txt \
          --result_hyp_file $resultdir/hyp.txt \
          --chunk_length $chunk_length > $resultdir/decode.log 2>&1
      done
    done
  done
  echo "[Stage 3] Evaluation of Whisper Models Finished."
fi
