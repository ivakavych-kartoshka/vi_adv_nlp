# Appendix: ViDeBERTa (`Fsoft-AIC/videberta-base`) Convergence Diagnostics

`Fsoft-AIC/videberta-base` failed non-vacuous convergence thresholds across all 4 fp32 runs and was quarantined from the main cross-backbone table in favor of `uitnlp/visobert`.

- `vihsd/videberta_standard_fp32_s42`: Clean F1=39.30% (f1_class_0=82.56%, f1_class_1=3.09%, f1_class_2=32.23%), Avg S3=31.56%
- `vihsd/videberta_evidence_robust_fp32_s42`: Clean F1=39.49% (f1_class_0=85.92%, f1_class_1=0.43%, f1_class_2=32.10%), Avg S3=35.62%
- `victsd/videberta_standard_fp32_s42`: Clean F1=53.61% (f1_class_0=89.19%, f1_class_1=18.03%), Avg S3=50.27%
- `victsd/videberta_evidence_robust_fp32_s42`: Clean F1=49.81% (f1_class_0=80.02%, f1_class_1=19.60%), Avg S3=49.77%

## Diagnosis Log (`logs/videberta_diagnosis.txt`)
```text
=== 1. Fsoft-AIC/videberta-base State Dict & Tokenizer Inspection ===
Config model_type: deberta-v2 | hidden_size: 768 | vocab_size: 128000
word_embeddings.weight shape: (128000, 768) mean/std: (-0.014107, 0.127563)
word_embeddings._weight shape: (128000, 768) mean/std: (-6.9e-05, 0.105347)
max_abs_diff(weight, _weight): 2.06640625
Sample tokenize unsegmented: ['▁Sản', '▁phẩm', '▁dùng', '▁tốt', '▁lắm']
Sample tokenize segmented: ['▁Sản_phẩm', '▁dùng', '▁tốt', '▁lắm']

=== 2. Check AutoModel vs AutoModelForSequenceClassification keys ===

Loading weights:   0%|          | 0/198 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 198/198 [00:00<00:00, 27024.80it/s]
[transformers] [1mDebertaV2Model LOAD REPORT[0m from: Fsoft-AIC/videberta-base
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
mask_predictions.dense.weight              | UNEXPECTED |  | 
mask_predictions.dense.bias                | UNEXPECTED |  | 
mask_predictions.classifier.weight         | UNEXPECTED |  | 
mask_predictions.LayerNorm.bias            | UNEXPECTED |  | 
deberta.embeddings.word_embeddings._weight | UNEXPECTED |  | 
mask_predictions.LayerNorm.weight          | UNEXPECTED |  | 
mask_predictions.classifier.bias           | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
<stdin>:24: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
[transformers] Could not extract SentencePiece model from /home/ubuntu/.cache/huggingface/hub/models--uitnlp--visobert/snapshots/80164d176be1df83c1c6ded102ae222efa10d6fb/sentencepiece.bpe.model using sentencepiece library due to 
SentencePieceExtractor requires the protobuf library but it was not found in your environment. Check out the instructions on the
installation page of its repo: https://github.com/protocolbuffers/protobuf/tree/master/python#installation and follow the ones
that match your environment. Please note that you may need to restart your runtime after installation.
. Falling back to TikToken extractor.
Loaded word_embeddings.weight mean/std: -0.014107 0.127563
Note: _weight is an extra DeBERTa v1/v2 checkpoint key; word_embeddings.weight IS loaded, while lr=1e-5 + class_weights on unsegmented text caused slow/under-trained convergence (loss 1.07->1.04).

=== 3. Check uitnlp/visobert ===
Traceback (most recent call last):
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/convert_slow_tokenizer.py", line 1977, in load_tiktoken_bpe
    from tiktoken.load import load_tiktoken_bpe
ModuleNotFoundError: No module named 'tiktoken'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "<stdin>", line 29, in <module>
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/models/auto/tokenization_auto.py", line 1020, in from_pretrained
    return tokenizer_class.from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 1779, in from_pretrained
    return cls._from_pretrained(
           ^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/tokenization_utils_base.py", line 1970, in _from_pretrained
    init_kwargs = cls.convert_to_native_format(**init_kwargs)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/tokenization_utils_tokenizers.py", line 227, in convert_to_native_format
    local_kwargs = cls._convert_from_tiktoken(vocab_file, local_kwargs)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/tokenization_utils_tokenizers.py", line 288, in _convert_from_tiktoken
    base_vocab_size = len(TikTokenConverter.load_tiktoken_bpe(vocab_file))
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/thuan_workspace/env/lib/python3.12/site-packages/transformers/convert_slow_tokenizer.py", line 1979, in load_tiktoken_bpe
    raise ValueError(
ValueError: `tiktoken` is required to read a `tiktoken` file. Install it with `pip install tiktoken`.

Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 27406.48it/s]
[transformers] [1mXLMRobertaModel LOAD REPORT[0m from: uitnlp/visobert
Key                       | Status     | 
--------------------------+------------+-
lm_head.bias              | UNEXPECTED | 
lm_head.layer_norm.weight | UNEXPECTED | 
lm_head.dense.bias        | UNEXPECTED | 
lm_head.dense.weight      | UNEXPECTED | 
lm_head.layer_norm.bias   | UNEXPECTED | 
pooler.dense.bias         | MISSING    | 
pooler.dense.weight       | MISSING    | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
- MISSING:	those params were newly initialized because missing from the checkpoint. Consider training on your downstream task.
visobert OK: xlm-roberta | hidden: 768 | vocab: 15004
visobert tokenize: ['▁S', 'ản', '▁ph', 'ẩm', '▁d', 'ùng', '▁t', 'ốt', '▁l', 'ắm', ',', '▁ko', '▁bị', '▁l', 'ỗi']
```
