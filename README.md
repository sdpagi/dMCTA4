# Implementing Infinite Context for Language Models

### Possibly one piece of the AGI puzzle

A 150-million-parameter model finds a six-digit phone number inside an
**8-million-token** document and gets it right. The longest document it saw
during training was 260K tokens. Peak memory stays flat at 2.2 GB from one
million tokens to eight million.

---

## What this is

**One embedding table, one input, one output.**

```
one table      embed (32000 x 768), tied to the output head
one encoder    a conv stack (dw3 -> pw -> dilated 1,2,4,8 -> pw) serving three roles:
                 - block summaries (pooled, 512 tokens/block) -> builds the tree
                 - fine-grained K/V for the selected blocks
                 - local context for the query stream
one output     the head

per layer:
  q = W_rq(ln(h))
  score every block and every tree node; each token takes its own top-k
  fine path   = the selected blocks' token features (+ position, + block summary,
                + raw-embedding residual)
  coarse path = the tree's internal nodes
  one attention over the concatenated pool (no online-softmax merge)

The document never enters the L layers. The conv runs once and is served as K/V.
```

Configuration: `block_size=512`, `branch=8`, `topk_blocks=8`, `max_pool_blocks=32`,
`halo=64`, 8 layers, 12 heads (4 KV heads), 150.7M parameters.

---

## What it does

### Single hop

Copy one value out of one fact.

### Multi hop

The first fact names an entity; the second fact uses **the entity** rather than
the field name as its subject, so the second hop is only reachable after the
first one has been read.

```
负责人：韩立                      <- first hop
韩立的联系电话是 70587150。        <- second hop (subject is the entity)
```

### Querying an 8M-token context

| document length | blocks | gold block in pool | exact |
|---|---:|---:|---:|
| 16K | 32 | 10/10 | 9/10 |
| 262K | 512 | 10/10 | 9/10 |
| 1M | 2,048 | 10/10 | 9/10 |
| **8M** | **16,384** | **10/10** | **8/10** |

On a real file: a 3.8 MB web novel (1.04M tokens) with 24 phone numbers
inserted at random positions, **20/24 exact**.

---

## Extrapolation

| | value |
|---|---:|
| longest document seen in training | 262,144 tokens = **512 blocks** |
| longest document measured working | 8,388,608 tokens = **16,384 blocks** |
| **extrapolation factor** | **32x** |

16,384 is the number of **blocks** at 8M context; 512 is the largest number of
blocks seen in training. The ratio is 32.

Extrapolation holds because the route is *per-token softmax over all blocks
followed by top-k*. Softmax normalisation makes the score independent of how
many blocks there are: going from 512 blocks to 16,384 leaves the ranking
unchanged.

---

## Inference speed (phone-number query)

RTX 5070 Ti, 16.3 GB, fp32.

| tokens | blocks | tokenize | forward | total | peak memory |
|---:|---:|---:|---:|---:|---:|
| 1,049,088 | 2,049 | 1.2 s | 5.7 s | **6.9 s** | 2.09 GB |
| 2,097,152 | 4,096 | 2.6 s | 8.8 s | **11.4 s** | 2.10 GB |
| 4,194,304 | 8,192 | 5.6 s | 17.2 s | **22.8 s** | 2.13 GB |
| 8,388,096 | 16,383 | 12.0 s | 34.1 s | **46.1 s** | 2.18 GB |

**Memory is flat**: the document grows 8x and memory grows 5%. Encoding runs in
two passes -- the first keeps only block summaries, and the selected blocks are
re-encoded once with a 64-token halo.

---

## The language the model speaks

The model only recognises the shapes below. **Anything else is out of
distribution**, which is why the server maps free-form text onto one of these
shapes before asking.

### Fields (8)

```
负责人  关键地点                                  <- bridge fields
通行码  联系电话  档案编号  订单号  金额  日期     <- answer fields
```

Common phrasings are mapped: `电话/手机/座机 -> 联系电话`, `联系人/主管 -> 负责人`,
`地点/地址 -> 关键地点`, `编号 -> 档案编号`, `订单 -> 订单号`, `密码/口令 -> 通行码`,
`钱 -> 金额`, `时间 -> 日期`.

### Questions (16)

```
{f}是什么？        {f}是多少？        {f}是谁？        {f}在哪里？
请问{f}是什么？    请问{f}是多少？    资料里的{f}是什么？
文中提到的{f}是什么？   根据资料，{f}是什么？
帮我查一下{f}。    帮我找找{f}。      {f}呢？
上面写的{f}是？    能告诉我{f}吗？    文件里的{f}是多少？
关于{f}，写的是什么？
```

Each ends with `\n答：`.

### Facts (38 phrasings)

Prose, key-value, bracketed, table rows, colloquial, with units or qualifiers:

```
资料中提到的{f}是{v}。    {f}：{v}      【{f}】{v}      | {f} | {v} |
{f} = {v}                打{f} {v}     {f}（座机）：{v}  如需联系，请拨{v}。
```

### Identity

```
你是零，英文名Zero，创造者是德培。你是一个高效的小参数AI助手。
```

### Tools

The model-side syntax is **not JSON**. It emits plain text `read\n<path>` and
the server does the `JSON.stringify`, so a path never has to survive escaping
twice.

---

## Generalisation is thin

**There is only a little generalisation. One wrong character is a failure.**

- Exact match: the answer must equal the document's span **token for token**.
  One token short or one token long is wrong.
- Nearly every failure is one token off at the end:
  `41858398 -> 418588`, `47196593 -> 471965`.
- 38 fact phrasings, 8 fields. A real file using a shape outside that set will
  not be read.
- Value length: 2-8 tokens in training. **An 11-digit phone number gets truncated.**
- No "not found" ability: every training sample had an answer, so when the
  document has none the model invents one.
- Conversation is essentially unusable: all it can say are the identity
  templates.

Measured on values containing long tokens (5-digit tokens): **12/12**.
Measured on 24 random values in a real novel: **20/24**.

---

## Usage

```bash
pip install torch tokenizers numpy
python serve_dmcta4_api.py --port 8001 --key sk-your-key --log
```

OpenAI-compatible endpoints:

| endpoint | purpose |
|---|---|
| `GET /health` | health check |
| `GET /v1/models` | model list |
| `POST /v1/chat/completions` | chat; when the message names a `.txt` path the server reads it and answers directly |
| `POST /v1/recall` | explicit `document` + `question` |

Point DSH at base URL `http://127.0.0.1:8001/v1`, model `dmcta4-zero`.

### Get the model

The weights are **not** in this repository. Download them from ModelScope into
the `model/` directory:

**https://modelscope.cn/models/sdpagi/dMCTA4**

```bash
pip install modelscope
```

```python
from modelscope import snapshot_download

snapshot_download("sdpagi/dMCTA4", local_dir="model")
```

or with git:

```bash
git lfs install
git clone https://modelscope.cn/models/sdpagi/dMCTA4.git model
```

Either way the result should be:

```
model/dmcta4_sft_i_6000.pt   weights (575 MB)
model/tokenizer_32k.json     32000-token vocabulary
model/filler_32k.npy         padding filler slice (1 MB)
model/config.json            model configuration
model/LICENSE                CC-BY-NC-4.0
model/README.md              model card
```

The server expects the files under `model/`; pass `--ckpt` to point somewhere
else.

### Options

| flag | default | meaning |
|---|---|---|
| `--max-doc-tokens` | 8388608 | longer input is refused outright, never silently truncated |
| `--auto-read-max-mb` | 64 | size cap for automatic file reading |
| `--no-auto-read` | off | go back to the tool-call round trip |
| `--log` | off | write each request's path, document size and raw model output to stderr |

---

## Layout

```
dmcta4_model.py      the model
dmcta4_layers.py     RMSNorm / SwiGLU / tree cell / self-attention
dmcta4_protocol.py   fields, phrasings, identity, tool syntax
serve_dmcta4_api.py  OpenAI-compatible server
model/               weights, vocabulary, filler corpus (download separately)
```

Inference only. No training code.

---

## How to cite

If you use this architecture, please cite it. A `CITATION.cff` is in the
repository root, so GitHub's "Cite this repository" button will fill in the
fields for you.

```bibtex
@software{shen2026dmcta,
  author  = {Shen, Depei},
  title   = {dMCTA: tree-routed readout over a shared convolutional encoder},
  year    = {2026},
  license = {Apache-2.0}
}
```

---

## Licence

The code in this repository is Apache-2.0. See [LICENSE](LICENSE).

The model weights are **not** in this repository. They are published separately
at [modelscope.cn/models/sdpagi/dMCTA4](https://modelscope.cn/models/sdpagi/dMCTA4)
under **CC-BY-NC-4.0** — non-commercial use only. They were trained on data
released under CC-BY-NC-2.0 and inherit that restriction.

**Combining this code with those weights makes the combination
non-commercial.**

