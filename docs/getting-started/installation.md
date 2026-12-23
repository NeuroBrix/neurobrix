# Installation

NeuroBrix requires Python 3.10 or newer. See the
[releases page](https://github.com/NeuroBrix/neurobrix/releases) for published versions and release notes.

NeuroBrix has two engines:

- The **Triton engine** (`--triton`) runs on [nbxtensor](https://github.com/NeuroBrix/nbxtensor)
  and Triton. It needs no PyTorch.
- The **PyTorch engine** (`--compiled`, `--sequential`) needs PyTorch, installed from the index
  that matches your hardware.

With no mode flag, a run takes the PyTorch engine where PyTorch is installed and the Triton
engine where it is not. Its launch line says which.

## NVIDIA GPU (Linux), Triton engine

Install the NVIDIA driver, then:

```bash
pip install neurobrix
neurobrix setup
neurobrix doctor
```

Without PyTorch the run takes the Triton engine (`engine: triton (torch not installed)`). The
CUDA runtime library comes with nbxtensor; nothing else is needed.

## NVIDIA GPU (Linux / Windows), PyTorch engine

Install NeuroBrix, then run `neurobrix setup --branch pytorch` (or `neurobrix setup` on Windows)
: it detects your OS, GPU, and driver and installs the matching PyTorch build automatically:

```bash
pip install neurobrix
neurobrix setup --branch pytorch
neurobrix doctor
```

The PyTorch engine uses `torch==2.14.0` (a CUDA build such as `2.14.0+cu126` qualifies) and refuses
any other version, older or newer, by name before any weight loads.

### NVIDIA V100 (Volta)

Current CUDA 13 builds of PyTorch no longer support Volta. `neurobrix setup --branch pytorch`
automatically selects the validated `cu126` build (`torch==2.14.0+cu126`) for Volta GPUs.

## macOS (Metal)

The Triton engine runs on a Mac's GPU through Metal. PyPI publishes no Triton for macOS:
`install-metal` installs NeuroBrix's Triton build for Apple GPUs
([NeuroBrix/triton-ext](https://github.com/NeuroBrix/triton-ext)), each wheel checked against
the sha256 written in nbxtensor. Wheels exist for Apple-silicon Macs on macOS 14 or later, under CPython 3.10 to 3.15;
`install-metal` installs the build for your macOS and Python.
`neurobrix setup` runs `python -m nbxtensor install-metal` for you:

```bash
pip install neurobrix
neurobrix setup
neurobrix doctor
```

Xcode's Metal toolchain is the other requirement.
The PyTorch engine also runs on the Apple GPU, through MPS: `pip install neurobrix` then `neurobrix setup --branch pytorch`.

## Windows

Windows defaults to the PyTorch engine (`--compiled`, `--sequential`), and also supports `--triton`
when `triton-windows>=3.5.0` is installed. On Windows, run `pip install neurobrix`, then
`neurobrix setup` (which detects your GPU and driver, installs the matching PyTorch build, and
deploys the Microsoft Visual C++ runtime app-locally if `c10.dll` cannot load), and `neurobrix doctor`.

## CPU only

```bash
pip install neurobrix
neurobrix setup --branch pytorch
```

To run on the CPU of a machine that has an NVIDIA GPU, set `CUDA_VISIBLE_DEVICES=-1` in the
shell that starts `neurobrix run` or `neurobrix serve` (works on Linux, macOS, and Windows).

## What gets installed

`pip install neurobrix` installs nbxtensor, Triton (on Linux x86_64 and aarch64), numpy,
safetensors, PyYAML, pydantic, packaging, Jinja2, Pillow, opencv-python-headless, soundfile,
imageio-ffmpeg, requests and tqdm, and the grammar engine `nbxgrammar` (on Linux x86_64 and aarch64, macOS arm64 and
x86_64, Windows x86_64 and ARM64). PyTorch is not among them: `neurobrix setup`
installs the PyTorch build matched to your hardware when you need the PyTorch engine. Tokenizers and audio front-ends are read from the model's container, so no
vendor model library is needed to run a model.

## Check the installation

```bash
neurobrix doctor
```

`doctor` checks that the `neurobrix` command is on your PATH, whether the Triton engine can run
(nbxtensor, Triton and a GPU runtime), which PyTorch build is installed if any, and whether it
can see the GPUs your driver reports. It exits non-zero when neither engine can run.

## Troubleshooting

### "Torch not compiled with CUDA enabled", or `doctor` reports no GPU for PyTorch

The installed PyTorch is a CPU build, or a CUDA build your driver or GPU cannot serve. Run
`neurobrix setup --branch pytorch` (or `neurobrix setup` on Windows) to install the validated
PyTorch build matched to your OS, GPU, and driver:

```bash
neurobrix setup --branch pytorch
neurobrix doctor
```

## Development install

```bash
git clone https://github.com/NeuroBrix/neurobrix.git   # or https://gitlab.com/neurobrix/Neurobrix.git
cd neurobrix
pip install -e ".[dev]"
neurobrix --help
```

Without installing, `PYTHONPATH=src python -m neurobrix --help` also works from the checkout,
once its dependencies are installed.
