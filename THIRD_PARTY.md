# Third-party materials and dependencies

## Included material

The vector figures use subsets of [Liberation Serif and Liberation Mono 2.1.5](https://github.com/liberationfonts) (regular, italic and bold serif; regular mono), limited to printable ASCII and a few typographic marks. As the SIL Open Font License requires for modified versions, the subsets are renamed TTSerif and TTMono. The [copyright notice and license](analysis/fonts/LICENSE.txt) must stay with the subsets. The figures include the required typefaces. No external dataset, inference library source, tokenizer or model weights are bundled.

## Separately obtained model

The [NPR-4B model card](https://huggingface.co/bigai-NPR/NPR-4B) links to the [Native Parallel Reasoner repository](https://github.com/bigai-nlco/Native-Parallel-Reasoner). That repository identifies its code license as MIT. The card does not state an explicit weight license. We make no claim of permission to redistribute the weights. Review upstream terms and obtain clarification from the maintainers for additional uses. The [exact snapshot](https://huggingface.co/bigai-NPR/NPR-4B/tree/4e108aa0b95103716e4a914ce2323f53bb68e048) is identified in [the inference settings](configs/inference.json) with per-asset digests.

## Software installed separately

The CPU replay uses [CPython](https://docs.python.org/3.12/license.html) under the PSF license and its included notices. GPU sampling also relies on [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html) and a compatible driver under their respective terms. The cloud-specific archival supervisor uses the host's Colab environment. Neither a hosted inference service nor an API credential is needed for the offline analysis or local generation.

These are the top-level entries in [requirements-gpu.txt](requirements-gpu.txt). Links lead to upstream release metadata. A BSD family label leaves the exact conditions to the corresponding distribution.

| Distribution | Recorded version | License family |
|---|---|---|
| [numpy](https://pypi.org/project/numpy/2.2.6/) | 2.2.6 | BSD |
| [vllm](https://pypi.org/project/vllm/0.10.2/) | 0.10.2 | Apache-2.0 |
| [torch](https://pypi.org/project/torch/2.8.0/) | 2.8.0 | BSD |
| [torchvision](https://pypi.org/project/torchvision/0.23.0/) | 0.23.0 | BSD |
| [torchaudio](https://pypi.org/project/torchaudio/2.8.0/) | 2.8.0 | BSD |
| [xformers](https://pypi.org/project/xformers/0.0.32.post1/) | 0.0.32.post1 | BSD |
| [transformers](https://pypi.org/project/transformers/4.55.4/) | 4.55.4 | Apache-2.0 |
| [tokenizers](https://pypi.org/project/tokenizers/0.21.4/) | 0.21.4 | Apache-2.0 |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/0.34.4/) | 0.34.4 | Apache-2.0 |
| [safetensors](https://pypi.org/project/safetensors/0.6.2/) | 0.6.2 | Apache-2.0 |
| [numba](https://pypi.org/project/numba/0.61.2/) | 0.61.2 | BSD |
| [setuptools](https://pypi.org/project/setuptools/79.0.1/) | 79.0.1 | MIT |
| [openai](https://pypi.org/project/openai/1.102.0/) | 1.102.0 | Apache-2.0 |
| [Jinja2](https://pypi.org/project/Jinja2/3.1.6/) | 3.1.6 | BSD |
| [MarkupSafe](https://pypi.org/project/MarkupSafe/3.0.4/) | 3.0.4 | BSD |

The OpenAI client package is an environment dependency. This experiment used local inference. The [full version list](pins.txt) records the installed environment, including transitive dependencies. [Package index](DEPENDENCIES.md) lists release-page locations for the recorded versions. A recorded version does not guarantee future wheel availability. Consult each wheel's license and bundled notices before redistributing an environment. No comprehensive audit of transitive terms or binary compatibility is implied.
