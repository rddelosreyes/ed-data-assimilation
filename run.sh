#!/bin/bash

echo "Running true system for non-MCI scenarios"
python main.py -f config/real_normal/real_normal.yaml
python main.py -f config/real_normal/real_normal1.yaml

echo "Running true system for MCI scenarios"
python main.py -f config/real_mci/real_mci_a.yaml
python main.py -f config/real_mci/real_mci_a1.yaml
python main.py -f config/real_mci/real_mci_a2.yaml
python main.py -f config/real_mci/real_mci_a3.yaml
python main.py -f config/real_mci/real_mci_a4.yaml

python main.py -f config/real_mci/real_mci_b.yaml
python main.py -f config/real_mci/real_mci_b1.yaml
python main.py -f config/real_mci/real_mci_b2.yaml
python main.py -f config/real_mci/real_mci_b3.yaml
python main.py -f config/real_mci/real_mci_b4.yaml

python main.py -f config/real_mci/real_mci_c.yaml
python main.py -f config/real_mci/real_mci_c1.yaml
python main.py -f config/real_mci/real_mci_c2.yaml
python main.py -f config/real_mci/real_mci_c3.yaml
python main.py -f config/real_mci/real_mci_c4.yaml

echo "Running simulations with and without data assimilation"
python main.py -f config/simulation_normal_non/simulation_normal_non.yaml
python main.py -f config/simulation_normal_da/simulation_normal_da.yaml

python main.py -f config/simulation_mci_non/simulation_mci_non_a.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_a1.yaml
python main.py -f config/simulation_mci_non/simulation_mci_non_b.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_b1.yaml
python main.py -f config/simulation_mci_non/simulation_mci_non_c.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_c1.yaml

python main.py -f config/simulation_mci_non/simulation_mci_non_a_h.yaml
python main.py -f config/simulation_mci_non/simulation_mci_non_b_h.yaml

echo "Running simulations with data assimilation with varying levels of observation noise"
python main.py -f config/simulation_mci_da/simulation_mci_da_a2.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_b2.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_c2.yaml

python main.py -f config/simulation_mci_da/simulation_mci_da_a3.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_b3.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_c3.yaml

python main.py -f config/simulation_mci_da/simulation_mci_da_a4.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_b4.yaml
python main.py -f config/simulation_mci_da/simulation_mci_da_c4.yaml