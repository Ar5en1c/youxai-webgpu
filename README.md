# youxai-webgpu

Runs language models inside a browser tab, on the visitor's own graphics card. It opens ordinary `.gguf` files from Hugging Face. There's no server behind it, no WASM and nothing else to install.

[Try the demo](https://ar5en1c.github.io/youxai-webgpu/demo/). It starts with a 10 second test of your graphics card that downloads nothing.

```bash
npm install youxai-webgpu
```

```ts
import { loadGguf } from 'youxai-webgpu';

const engine = await loadGguf(
  'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf',
  { maxContext: 2048, cache: 'opfs' },
);

for await (const chunk of engine.generate([{ role: 'user', content: 'Say hello.' }], { maxNewTokens: 64 })) {
  console.log(chunk.text);
}
```

`cache: 'opfs'` keeps the model on the visitor's computer, so the next visit opens it without a download. Leave it out and nothing is saved.

It's alpha, and the API will change.

## How fast is it

Tokens a second in Chrome 159, against wllama 4.1.0, which is llama.cpp for the browser. Both engines loaded the same file.

| Model | Machine | youxai-webgpu | with drafting | wllama | wllama, drafting |
|---|---|---:|---:|---:|---:|
| Qwen3.5-4B, Q4_K_M | RTX 5070 | about 146 | 201 to 238 | 63 to 64 | 56 to 77 |
| Qwen3.5-4B, Q4_K_M | Apple M1 | 18.5 to 18.6 | 25.9 to 30.0 | 8.3 | 5.1 to 6.6 |
| Ternary-Bonsai-2-4B, Q2_0 | RTX 5070 | about 210 | 245 to 274 | about 43 | |
| Ternary-Bonsai-2-4B, Q2_0 | Apple M1 | 36 to 37 | 55 to 67 | about 9 | |

Drafting means a small helper guesses the next few words and the model checks them in one go. The text stays the same as without it.

I ran these on December 24, 2026 with the 0.5.1 builds, on one Mac and one PC, with four prompts and 128 new tokens each. wllama ran at its default settings with every layer on the graphics card. I haven't raced a newer build. Bonsai's drafting needs a file we packed ourselves, and wllama can't open that one, so its column is empty there.

### Drafting outside English

The helper used to pick from a fixed list of mostly English word pieces. In 0.5.5, a build I never released, that made drafting slower than no drafting over ten prompts in Hindi, Chinese, Japanese, Russian and Arabic. In 0.5.6 the list follows the text. These are tokens a second on the same ten prompts, with OCC-4B (`IQ4_XS`) in Chrome 159 and two guesses at a time.

| Machine | no drafting | with drafting | gain |
|---|---:|---:|---:|
| Apple M1 | 21.55 | 31.92 | 1.48x |
| RTX 5070 | 168.2 | 192.1 | 1.14x |

Every reply matched plain decoding, and both machines gave the same text on all 18 test prompts (these ten, six in English and two mixed). Claude Opus 5.6 ran the RTX 5070 test and nobody has audited that one yet. Gemini 4 Neon audited the M1 run.

Drafting needs a file that has its own draft layer, like [`OCC-4B-IQ4_XS.gguf`](https://huggingface.co/occ-ai/OCC-4B-GGUF). You ask for it like this:

```ts
engine.generate([{ role: 'user', content: 'भारत की राजधानी क्या है?' }], { drafter: 'mtp', draft: 2, maxNewTokens: 64 });
```

We don't win everywhere. In my November test LiteRT-LM got the first word out 3.1 to 7.2 times sooner on Gemma 4 with the RTX 5070. The races against WebLLM and Transformers.js, and every limit, are in [the details](docs/DETAILS.md).

## What it can run

- GGUF files of Llama 3, SmolLM2, SmolLM3, Qwen2, Qwen3, Qwen3.5 and Phi-3, from 1 bit up to F32
- The text side of LFM3-Omni 2B, and d1, a small model that picks one option from a list
- Gemma 4 E2B from Google's own files

You can also swap LoRA adapters without reloading, ask several questions about one long text at the same time, and save a prompt it has already read. [The details](docs/DETAILS.md) show how.

## Where it's been tested

I have an Apple M1 (Chrome, Edge and Safari 27) and an RTX 5070 on Windows (Chrome). Saving models has only been tested on the M1, in Chrome and Safari.

Nobody has run it on Intel, AMD, Qualcomm or Mali graphics yet. There are slower shaders for cards that lack the newer features, and they pass on my two machines, but that isn't the same as running on yours. If you have one of those cards, please open the demo and tell me in an issue what happened.

## It checks the card's math

Some graphics cards return wrong numbers without any error. I found that out the hard way with [a bug on NVIDIA cards](https://crbug.com/535116173) that turned a model's answers into fluent nonsense. So when a model loads, the engine tests its new fast shaders against the right answer, worked out on the CPU, and switches to the older ones if they disagree. The draft list shaders new in 0.5.6 aren't part of that test. If they go wrong you lose speed, and the text stays the same.

## Coming from 0.5.6

- If you use `prefixCache` and `drafter: 'mtp'` together, 0.5.6 can get the first token of a reply wrong, and you won't see an error. 0.5.3 has the same bug. 0.5.7 fixes it.
- Prompts you saved with 0.5.6 still open.

## Coming from 0.5.3

- Saved prompts have to be made again for K-quant and `IQ4_XS` models.
- Qwen3.5 files used to cut Hindi and Thai words at every vowel sign, so Hindi took 1.53x as many tokens as it should. That's fixed. Saved Hindi and Thai prompts for those models need making again too.
- On NVIDIA cards, pass `draft: 2` when you draft. The automatic setting is slower there for now.

## Coming from 0.4.0

- Saved prompts have to be made again.
- A complete Gemma copy still opens, offline too. A Gemma download that stopped halfway starts over, because 0.4.0 didn't note which version of the file it had.
- If you wrote your own file source, it can now get up to 3 reads at once. Pass `coalesce: false` to go back to one.

0.5.0, 0.5.1, 0.5.2, 0.5.4 and 0.5.5 never went to npm.

## More

- [Details](docs/DETAILS.md): every table with its test file, all the options and the older versions
- [Changelog](CHANGELOG.md)
- [How saving works](docs/OPFS_MODEL_CACHE_DESIGN.md), and what it doesn't check

Most of the engine and demo code was written with Claude Code, which also ran many of the benchmark jobs. Kuldeep Singh designed the architecture, the experiments and the checks, and verified every receipt.

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model weights aren't in this repo and have their own licenses.
