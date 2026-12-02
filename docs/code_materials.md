!!! info "Github repository"
    # Site and code repository
    The associated course repository, can be found at [this adress](https://github.com/OpenAdalab/course_initiation_scientific_python)

    ## Exercices
    You can view and download all the notebooks exercices from the [notebook folder](https://github.com/OpenAdalab/course_initiation_scientific_python/tree/main/notebooks)

!!! tip "Installing Python and JupyterLab (Windows / macOS / Linux)"
    To follow the exercises, you need a Python distribution with JupyterLab. We recommend **Miniconda**, a lightweight installer for conda, used from the command line. A graphical alternative (**Anaconda Navigator**) is also described below, but note that it is **not** simply a GUI added on top of Miniconda — choose one of the two paths, don't install both independently.

    ## Option A — Miniconda (command line, recommended)

    1. Download and install Miniconda for your OS, keeping the default options:
        - [Miniconda installers (Windows, macOS, Linux)](https://www.anaconda.com/docs/getting-started/miniconda/install)

    2. Open a terminal (**Anaconda Prompt** on Windows, or any terminal on macOS/Linux) and create a dedicated environment with JupyterLab:

        ```bash
        conda create -n python-training python=3.13 jupyterlab numpy pandas matplotlib seaborn scipy -y
        conda activate python-training
        ```

    3. Launch JupyterLab:

        ```bash
        jupyter lab
        ```

        This opens JupyterLab in your browser, ready to open the course notebooks from the [notebook folder](https://github.com/OpenAdalab/course_initiation_scientific_python/tree/main/notebooks).

    ## Option B — Anaconda Navigator (graphical interface)

    !!! warning
        Anaconda Navigator is a full distribution with its own conda installation, not an add-on for Miniconda. **Do not install the separate Anaconda Navigator installer if you already installed Miniconda** — this creates two independent, conflicting conda setups on your machine.

        If you already installed Miniconda (Option A) and only want a graphical interface, add Navigator to it instead:

        ```bash
        conda install anaconda-navigator -y
        ```

        then launch it with `anaconda-navigator` from the same terminal.

    If you are starting from scratch and prefer a graphical installer from the start, use Anaconda Navigator on its own (no Miniconda needed):

    - [Anaconda Navigator installers (Windows, macOS, Linux)](https://www.anaconda.com/docs/getting-started/anaconda/install)

    Once installed, open Navigator, select (or create) the `python-training` environment, then click **Launch** under the JupyterLab tile.

!!! abstract "Required packages and their role"
    All course notebooks rely on a small set of well-known scientific Python packages, already included in the `conda create` command above. Here is what each one is used for and why it matters for this course:

    - **[NumPy](https://numpy.org/)** — the foundation of scientific computing in Python. It provides the `ndarray` object for fast, vectorized operations on numerical data (arrays, linear algebra, random number generation). Almost every other package in this course is built on top of it.
    - **[pandas](https://pandas.pydata.org/)** — the main tool for handling structured, tabular data (think spreadsheets or CSV files) through its `DataFrame` object. Used throughout the course for loading, cleaning, filtering, and aggregating datasets.
    - **[SciPy](https://scipy.org/)** — extends NumPy with higher-level scientific algorithms. In this course, it is mainly used for curve fitting (`scipy.optimize.curve_fit`) and statistical distributions (`scipy.stats`), for example when fitting a model to simulated physics data.
    - **[Matplotlib](https://matplotlib.org/)** — the standard plotting library in Python, used to create static charts (histograms, scatter plots, line plots) to visualize data and results.
    - **[Seaborn](https://seaborn.pydata.org/)** — built on top of Matplotlib, it provides higher-level, more polished statistical visualizations (e.g. `sns.set_theme`) with less code, and integrates well with pandas `DataFrame`s.

    ### Verifying your installation

    Once your environment is activated, you can check that everything is installed correctly by running this snippet in a Jupyter notebook cell or a terminal:

    ```python
    import numpy, pandas, scipy, matplotlib, seaborn
    print("All packages imported successfully!")
    ```

    If you installed Miniconda without listing these packages at creation time (Option A, step 2), you can add them afterwards:

    ```bash
    conda activate python-training
    conda install numpy pandas matplotlib seaborn scipy -y
    ```