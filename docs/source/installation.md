# Installation

## Prerequisite

* conda: Make sure that you have conda installed (either via Miniconda or Anaconda). See the following link for installing miniconda on your local machine:

https://docs.conda.io/en/latest/miniconda.html

## Instructions

First, clone the `mom6_forge` GitHub repository as follows:

```bash
git clone https://github.com/NCAR/mom6_forge.git
```

Then, `cd` into your newly checked out `mom6_forge` clone and run the
following command to install `mom6_forge` and all dependencies.

```bash
cd mom6_forge
conda env create -f environment.yml
```

The above command creates a new conda environment called `mom6_forge`. You can
activate this environment by running:

```bash
conda activate mom6_forge
```

To confirm that the installation was successful, execute the following command:

```bash
python -c "import mom6_forge"
```

If no error message is displayed, then the installation is successful. Note that
you will need to activate the `mom6_forge` environment before every use.

## Conda Forge

```bash
conda install -c conda-forge mom6_forge
```

## PyPI (pip)

`mom6_forge` depends on [ESMPy](https://earthsystemmodeling.org/esmpy/), which must be installed before `mom6_forge` because it is not available on PyPI. Install it via conda first, then install `mom6_forge` with pip:

```bash
conda install esmpy
pip install mom6_forge
```

On Derecho, create the environment with `conda env create -f environment.yml` (see Instructions above). If you install with pip instead, use `pip install mom6_forge[ncar]` to get the matplotlib and ipympl versions that NCAR's JupyterHub needs.

## Requirements

- Python >=3.11.10, <3.15
- See [`environment.yml`](https://github.com/NCAR/mom6_forge/blob/main/environment.yml) for the full dependency list
