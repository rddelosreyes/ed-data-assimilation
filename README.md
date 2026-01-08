This code accompanies the following paper:

**Delos Reyes, R., Capurro, D., & Geard, N. (2026). _Data assimilation in emergency department simulations for real-time disaster response_. International Journal of Disaster Risk Reduction. [https://doi.org/10.1016/j.ijdrr.2026.105995](https://doi.org/10.1016/j.ijdrr.2026.105995)**

<img width="12500" height="5000" alt="IJDRR-D-25-03636_graphical_abstract" src="https://github.com/user-attachments/assets/18aa3c4a-91e1-475f-a948-c4e925d91f37" />

---

**Setting up the environment**
1. Download [anaconda](https://docs.anaconda.com/)
2. Run
    `conda env create --name edda -f edda.yaml`
3. Run
    `conda activate edda`

**Getting the required data**
1. Download the following datasets (they require credentialed access which can be requested at the provided websites)
    - [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/)
    - [MIMIC-IV-ED v2.2](https://physionet.org/content/mimic-iv-ed/2.2/)
2. Store the unzipped datasets inside the data folder
    - data/ed
    - data/hosp
    - data/icu

**Preprocessing the data**

Open the following Jupyter notebooks in the following order and run all cells:
1. `generate_patient_data.ipynb`&nbsp;&nbsp;\# To exclude patient records with invalid values
2. `generate_event_logs.ipynb`&nbsp;&nbsp;\# To convert the records to event logs
3. `generate_model_parameters.ipynb`&nbsp;&nbsp;\# To generate the parameters needed to run the ED simulation model

**Running the experiments**
1. Run
    `chmod u+x ./run.sh`
2. Run
    `./run.sh`

**Generating the figures**

Open the following Jupyter notebooks and run all cells:
   1. `plot_figure3.ipynb`
   2. `plot_figure4.ipynb`
   3. `plot_figure5.ipynb`
   4. `plot_figure6.ipynb`
   5. `plot_figure7.ipynb`
   6. `plot_figure8.ipynb`
