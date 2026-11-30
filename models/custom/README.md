# Custom models

Put each custom model in its own folder here (`models/custom/<name>/`), or import a ZIP from the **Models** page.
The tool checks it at start-up and with **Scan again**; only a model that passes every check is used.

A custom model must be a **regressor of the 0–100 reliability score** that reads the *anonymized* article text
(placeholders `[OUTLET]`, `[AUTHOR]`, `[URL]`, `[EMAIL]`, exactly as the tool shows it). The only accepted format is
**ONNX**: no Python code, no pickle, no custom operators are ever run.

```
models/custom/<name>/
  model.json        the manifest (below)
  model.onnx        the graph, one file (no external data)
  tokenizer.json    only for kind "tokens": a Hugging Face `tokenizers` file
  README.md, LICENSE  optional
```

```json
{
  "schema": 1,
  "name": "my-regressor",
  "kind": "tokens",
  "max_tokens": 4096,
  "normalization": "none",
  "training": {"held_out_fold": 3},
  "license": "CC-BY-4.0",
  "description": "ModernBERT fine-tuned on folds 1,2,4,5"
}
```

| field | values |
|---|---|
| `kind` | `"tokens"`: inputs `input_ids` and `attention_mask`, int64 `[batch, tokens]` (the tool tokenizes with `tokenizer.json`, truncates at `max_tokens` and pads on the right); `"text"`: input `text`, string `[batch, 1]` (e.g. a scikit-learn pipeline converted with `skl2onnx`) |
| output | exactly one, named `score`, float, shape `[batch]` or `[batch, 1]`, on the 0–100 scale |
| `normalization` | applied to the text before the model: `none`, `strip_accents_unicode`, `lowercase` |
| `training` | which outlets the model was trained on — decides where it may be used (leakage guard): `{"held_out_fold": k}` if trained on the paper's folds except *k* (`dataset/split.csv`); `{"outlets": "none_of_the_dataset"}` if trained on none of the paper's 226 outlets; `{}` if unknown (then it is never used on those outlets) |

## Checks

A model is `invalid` (with the reason shown) unless:

1. the manifest is valid, the folder holds only the files above (no links, no sub-folders), total size below 2 GB;
2. `onnx.checker` accepts the graph; only the operators built into ONNX and onnxruntime (domains `ai.onnx`,
   `ai.onnx.ml`, `com.microsoft`; never a custom-operator library); opset 13–21; no external data;
3. the inputs and the output are exactly as declared;
4. the **probe run** on the 20 synthetic articles of `dataset/probes.jsonl` passes: every score is a finite number
   between −20 and 120, not all scores are equal, scoring the same article twice gives the same score, scoring in a
   batch gives the scores of one-by-one scoring (within 0.001), and each article takes less than 30 s.

The model is identified by the SHA-256 of its files: if a file changes, it is checked again. Its predictions are
stored with that identity, marked as custom, and never mixed with the paper's models. Scores are clipped to 0–100 for
display (the raw value is kept).

## Example: a scikit-learn regressor

```python
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
onx = to_onnx(pipeline, initial_types=[("text", StringTensorType([None, 1]))],
              final_types=[("score", FloatTensorType([None, 1]))], target_opset=17)
open("models/custom/my-tfidf/model.onnx", "wb").write(onx.SerializeToString())
```

Note: `skl2onnx` does not support every `TfidfVectorizer` option (e.g. `strip_accents`); check that the ONNX scores
match your Python model before importing it.
