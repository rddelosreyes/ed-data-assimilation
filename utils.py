import numpy as np
import os
import pandas as pd
import pickle
import random
import time
import shutil

from environment import EDModel

def single_sample(params):
    simulation_type = params['simulation_type']

    if 'real' in simulation_type:
        if 'normal' in simulation_type:
            random.seed(params['seed'])
            np.random.seed(params['seed'])

            output_folder = params['output_folder']

            period_runin = params['period_runin']  # in days
            period_calibration = params['period_calibration']  # in days
            period_validation = params['period_validation']  # in days
            max_steps = (period_runin + period_calibration + period_validation) * 24 * 60  # in minutes
            validation_start = (period_runin + period_calibration) * 24 * 60  # in minutes

            model = EDModel(**params)
            for step_idx in range(max_steps):
                model.step()

                if model.schedule.time == validation_start:
                    with open(f'{output_folder}/validation_start_instance.pkl', 'wb') as file:
                        pickle.dump(model, file)

            with open(f'{output_folder}/validation_end_instance.pkl', 'wb') as file:
                pickle.dump(model, file)

            model.datacollector.collect(model)
            model.running = False

            model.df_synthetic_ehrs = pd.DataFrame.from_dict(model.synthetic_ehrs, orient='index')
            model.df_synthetic_ehrs.to_csv(f'{output_folder}/seed_{model._seed}.csv', index=False)

            model.df_synthetic_logs = pd.DataFrame.from_dict(model.synthetic_logs, orient='columns')
            model.df_synthetic_logs.to_csv(f'{output_folder}/logs_seed_{model._seed}.csv', index=False)

            return model.datacollector.get_model_vars_dataframe()

        elif 'mci' in simulation_type:
            random.seed(params['seed'])
            np.random.seed(params['seed'])

            output_folder = params['output_folder']
            validation_instance_path = params['reference_real']
            path_cohort_frequency = params['path_cohort_frequency']

            with open(f'{validation_instance_path}/validation_start_instance.pkl', 'rb') as file:
                model = pickle.load(file)

            with open(f'{output_folder}/validation_start_instance.pkl', 'wb') as file:
                pickle.dump(model, file)

            # Reset model parameters
            model.observation_noise = params['observation_noise']

            model.period_validation = params['period_validation']
            model.increase_arrival = params['increase_arrival']
            model.increase_acuity = params['increase_acuity']
            model.increase_retrospective = params['increase_retrospective']
            model.increase_type = params['increase_type']

            model.df_frequency_subcohort_increased = pd.read_csv(f'{path_cohort_frequency}/frequency_groupname_{model.increase_type}_{model.increase_retrospective}.csv', index_col='acuity').sort_values(['acuity']).reset_index()

            model.df_frequency_subcohort_increased['groupname'] = model.df_frequency_subcohort_increased['acuity'].astype(str) + '-' + model.df_frequency_subcohort_increased['disposition'].astype(str) + '-' + model.df_frequency_subcohort_increased['complexity'].astype(str)

            model.dict_frequency_per_acuity_increased = {}
            for acuity_val, disp_val, aecc_val, per_val in zip(model.df_frequency_subcohort_increased['acuity'], model.df_frequency_subcohort_increased['disposition'], model.df_frequency_subcohort_increased['complexity'], model.df_frequency_subcohort_increased['percent']):
                acuity_val = str(acuity_val)
                if acuity_val not in model.dict_frequency_per_acuity_increased.keys():
                    model.dict_frequency_per_acuity_increased[acuity_val] = {}

                grp_val = disp_val + '-' + aecc_val
                model.dict_frequency_per_acuity_increased[acuity_val][grp_val] = per_val

            # Run model
            max_steps = model.period_validation * 24 * 60  # in minutes
            for step_idx in range(max_steps):
                model.step()

            with open(f'{output_folder}/validation_end_instance.pkl', 'wb') as file:
                pickle.dump(model, file)

            model.datacollector.collect(model)
            model.running = False

            model.df_synthetic_ehrs = pd.DataFrame.from_dict(model.synthetic_ehrs, orient='index')
            model.df_synthetic_ehrs.to_csv(f'{output_folder}/seed_{model._seed}.csv', index=False)

            model.df_synthetic_logs = pd.DataFrame.from_dict(model.synthetic_logs, orient='columns')
            model.df_synthetic_logs.to_csv(f'{output_folder}/logs_seed_{model._seed}.csv', index=False)

            return model.datacollector.get_model_vars_dataframe()

def da_step(model_idx, da_hours):
    particle_patient_cnt = []
    particle_median_los = []

    for step_idx in range(60*da_hours):
        model_idx.step()

        if model_idx.schedule.time % 60 == 0:
            particle_patient_cnt.append(model_idx.state_patient_cnt[-1])
            particle_median_los.append(model_idx.state_median_los[-1])

    return model_idx, particle_patient_cnt, particle_median_los

def get_noisy_arrival_rate(model_instance, variance_val):
    noisy_arrival_rate = {}
    var_hourly_arrival = np.random.normal(0, variance_val)

    for key, val in model_instance.hourly_arrival_rate.items():
        if key in np.arange(1,9,1):
            noisy_arrival_rate[key] = max(1, val * (1+var_hourly_arrival))
        elif key in np.arange(9,17,1):
            noisy_arrival_rate[key] = max(3, val * (1+var_hourly_arrival))
        elif key in np.arange(17,25,1):
            noisy_arrival_rate[key] = max(2, val * (1+var_hourly_arrival))

    return noisy_arrival_rate, (1 + var_hourly_arrival)

def get_noisy_higher_acuity(model_instance, variance_val):
    noisy_frequency_list = []
    var_higher_acuity = np.random.normal(0, variance_val)

    acuity_name_list = model_instance.reference_df_frequency_acuity.acuity.tolist()
    reference_frequency_list = model_instance.reference_df_frequency_acuity.percent.tolist()
    reference_high_acuity_frequency = sum(reference_frequency_list[:2])
    reference_low_acuity_frequency = sum(reference_frequency_list[2:])

    modified_frequency_list = model_instance.df_frequency_acuity.percent.tolist()
    modified_high_acuity_frequency = sum(modified_frequency_list[:2])
    modified_low_acuity_frequency = sum(modified_frequency_list[2:])

    for acuity_idx, _ in enumerate(acuity_name_list):
        if acuity_idx in [0, 1]:
            new_frequency_val = (max(min(modified_high_acuity_frequency + var_higher_acuity, 1), 0)) * (reference_frequency_list[acuity_idx] / reference_high_acuity_frequency)
        else:
            new_frequency_val = (max(min((modified_low_acuity_frequency - var_higher_acuity), 1), 0)) * (reference_frequency_list[acuity_idx] / reference_low_acuity_frequency)
        noisy_frequency_list.append(new_frequency_val)

    noisy_higher_acuity = pd.DataFrame({
        'acuity': acuity_name_list,
        'percent': noisy_frequency_list
        })

    assert round(np.sum(noisy_frequency_list), 1) == 1.0, 'New frequency does not sum to 1'

    return noisy_higher_acuity, sum(noisy_higher_acuity[noisy_higher_acuity['acuity'].isin([1,2])]['percent'])

def get_noisy_admitted_patients(model_instance, variance_val):
    var_admitted_patients = np.random.normal(0, variance_val)

    reference_df_frequency = model_instance.reference_df_frequency_subcohort
    reference_df_frequency['endgroup'] = reference_df_frequency['disposition'] + '-' + reference_df_frequency['complexity']

    modified_df_frequency = model_instance.df_frequency_subcohort
    modified_df_frequency['endgroup'] = modified_df_frequency['disposition'] + '-' + modified_df_frequency['complexity']

    # Calculate relative and total frequencies for admitted and not admitted dispositions
    dict_relative_frequency = {}
    dict_total_frequency = {}
    for acuity_val in [1, 2, 3, 4, 5]:
        dict_relative_frequency[acuity_val] = {}
        dict_total_frequency[acuity_val] = {}
        for disp_val in ['HOME', 'ICU', 'WARD']:
            for comp_val in ['LOW', 'MODERATE', 'HIGH']:
                endgroup_val = disp_val + '-' + comp_val
                dict_relative_frequency[acuity_val][endgroup_val] = 0
                dict_total_frequency[acuity_val][endgroup_val] = 0

    for acuity_val in [1, 2, 3, 4, 5]:
        reference_df_acuity = reference_df_frequency[reference_df_frequency['acuity'] == int(acuity_val)]

        reference_df_disposition_admitted = reference_df_acuity[reference_df_acuity['disposition'].isin(['WARD', 'ICU'])].copy()
        reference_df_disposition_admitted['relative_freq'] = reference_df_disposition_admitted['percent'] / reference_df_disposition_admitted['percent'].sum()

        reference_df_disposition_notadmitted = reference_df_acuity[~reference_df_acuity['disposition'].isin(['WARD', 'ICU'])].copy()
        reference_df_disposition_notadmitted['relative_freq'] = reference_df_disposition_notadmitted['percent'] / reference_df_disposition_notadmitted['percent'].sum()

        modified_df_acuity = modified_df_frequency[modified_df_frequency['acuity'] == int(acuity_val)]
        modified_df_disposition_admitted = modified_df_acuity[modified_df_acuity['disposition'].isin(['WARD', 'ICU'])].copy()
        modified_df_disposition_notadmitted = modified_df_acuity[~modified_df_acuity['disposition'].isin(['WARD', 'ICU'])].copy()

        for idx, row in reference_df_disposition_admitted.iterrows():
            dict_relative_frequency[row['acuity']][row['endgroup']] = row['relative_freq']

        for idx, row in reference_df_disposition_notadmitted.iterrows():
            dict_relative_frequency[row['acuity']][row['endgroup']] = row['relative_freq']

        for idx, row in reference_df_disposition_admitted.iterrows():
            dict_total_frequency[row['acuity']][row['endgroup']] = modified_df_disposition_admitted['percent'].sum()

        for idx, row in reference_df_disposition_notadmitted.iterrows():
            dict_total_frequency[row['acuity']][row['endgroup']] = modified_df_disposition_notadmitted['percent'].sum()

    acuity_row = []
    disposition_row = []
    complexity_row = []
    percent_row = []
    for acuity_val in [1, 2, 3, 4, 5]:
        for disp_val in ['HOME', 'WARD', 'ICU']:
            for comp_val in ['LOW', 'MODERATE', 'HIGH']:
                grpname_val = str(acuity_val) + '-' + disp_val + '-' + comp_val
                endgrp_val = disp_val + '-' + comp_val

                if grpname_val in reference_df_frequency['groupname'].tolist():
                    if acuity_val != 5:
                        if disp_val in ['WARD', 'ICU']:
                            percent_row.append(max(min((dict_total_frequency[acuity_val][endgrp_val] + var_admitted_patients), 1), 0) * dict_relative_frequency[acuity_val][endgrp_val])
                        else:
                            percent_row.append(min(max((dict_total_frequency[acuity_val][endgrp_val] - var_admitted_patients), 0), 1) * dict_relative_frequency[acuity_val][endgrp_val])
                    else:
                        # acuity 5 only has ward disposition, so don't add for ICU
                        if disp_val in ['WARD']:
                            percent_row.append(max(min((dict_total_frequency[acuity_val][endgrp_val] + var_admitted_patients), 1), 0) * dict_relative_frequency[acuity_val][endgrp_val])
                        else:
                            percent_row.append(min(max((dict_total_frequency[acuity_val][endgrp_val] - var_admitted_patients), 0), 1) * dict_relative_frequency[acuity_val][endgrp_val])

                    acuity_row.append(acuity_val)
                    disposition_row.append(disp_val)
                    complexity_row.append(comp_val)

    noisy_admitted_patients = pd.DataFrame.from_dict({'acuity': acuity_row, 'disposition': disposition_row, 'complexity': complexity_row, 'percent': percent_row}).sort_values(['acuity', 'disposition', 'complexity'])

    for noisy_frequency_per_acuity in noisy_admitted_patients.groupby('acuity').percent.sum():
        assert round(np.sum(noisy_frequency_per_acuity), 1) == 1.0, 'New frequency does not sum to 1'

    df_temp = pd.merge(model_instance.df_frequency_acuity, noisy_admitted_patients, on='acuity', suffixes=('_grp', '_subgrp'))
    df_temp['adjusted_percentage'] = df_temp['percent_grp'] * df_temp['percent_subgrp']

    return noisy_admitted_patients, df_temp[df_temp['disposition'].isin(['WARD', 'ICU'])]['adjusted_percentage'].sum()

def initialise_particles(no_particles, validation_instance_path, type=None, variance_val_arrival=None, variance_val_acuity=None, variance_val_disposition=None):
    particles_model = []

    simulation_patient_cnt = []
    simulation_median_los = []

    simulation_param_arrivals = []
    simulation_param_acuity = []
    simulation_param_admitted = []
    simulation_param_disposition = []

    simulation_patient_cnt_acuity_1 = []
    simulation_patient_cnt_acuity_2 = []
    simulation_patient_cnt_acuity_3 = []
    simulation_patient_cnt_acuity_4 = []
    simulation_patient_cnt_acuity_5 = []
    simulation_patient_cnt_disposition_home = []
    simulation_patient_cnt_disposition_ward = []
    simulation_patient_cnt_disposition_icu = []

    simulation_median_los_acuity_1 = []
    simulation_median_los_acuity_2 = []
    simulation_median_los_acuity_3 = []
    simulation_median_los_acuity_4 = []
    simulation_median_los_acuity_5 = []
    simulation_median_los_disposition_home = []
    simulation_median_los_disposition_ward = []
    simulation_median_los_disposition_icu = []

    simulation_fixed_arrival = []
    simulation_fixed_acuity = []
    simulation_fixed_admission = []

    for particle_idx in range(no_particles):
        with open(f'{validation_instance_path}/validation_start_instance.pkl', 'rb') as file:
            model_sim = pickle.load(file)

        seed = os.getpid() + np.random.randint(0, 2**31)
        model_sim.reset_randomizer(seed)

        if type == 'da':
            assert variance_val_arrival != None, 'Provide variance value for arrival'
            assert variance_val_acuity != None, 'Provide variance value for acuity'

            # Arrival rate
            new_hourly_arrival_rate, sampled_arrival = get_noisy_arrival_rate(model_sim, variance_val_arrival)
            model_sim.hourly_arrival_rate = new_hourly_arrival_rate

            # High acuity
            new_df_frequency_acuity, sampled_acuity = get_noisy_higher_acuity(model_sim, variance_val_acuity)
            model_sim.df_frequency_acuity = new_df_frequency_acuity

            # Admitted patients
            new_df_frequency_subcohort, sampled_disposition = get_noisy_admitted_patients(model_sim, variance_val_disposition)
            model_sim.df_frequency_subcohort = new_df_frequency_subcohort

            model_sim.da_param_arrival = sampled_arrival
            model_sim.da_param_acuity = sampled_acuity
            model_sim.da_param_disposition = sampled_disposition

        particles_model.append(model_sim)

        simulation_patient_cnt.append(model_sim.state_patient_cnt[-1])
        simulation_median_los.append(model_sim.state_median_los[-1])

        simulation_param_arrivals.append(model_sim.parameter_hourly_arrivals[-1])
        simulation_param_acuity.append(model_sim.parameter_higher_acuity[-1])
        simulation_param_admitted.append(model_sim.parameter_admitted_patients[-1])
        simulation_param_disposition.append(model_sim.parameter_hourly_disposition[-1])

        simulation_patient_cnt_acuity_1.append(model_sim.state_patient_cnt_acuity_1[-1])
        simulation_patient_cnt_acuity_2.append(model_sim.state_patient_cnt_acuity_2[-1])
        simulation_patient_cnt_acuity_3.append(model_sim.state_patient_cnt_acuity_3[-1])
        simulation_patient_cnt_acuity_4.append(model_sim.state_patient_cnt_acuity_4[-1])
        simulation_patient_cnt_acuity_5.append(model_sim.state_patient_cnt_acuity_5[-1])
        simulation_patient_cnt_disposition_home.append(model_sim.state_patient_cnt_disposition_home[-1])
        simulation_patient_cnt_disposition_ward.append(model_sim.state_patient_cnt_disposition_ward[-1])
        simulation_patient_cnt_disposition_icu.append(model_sim.state_patient_cnt_disposition_icu[-1])

        simulation_median_los_acuity_1.append(model_sim.state_median_los_acuity_1[-1])
        simulation_median_los_acuity_2.append(model_sim.state_median_los_acuity_2[-1])
        simulation_median_los_acuity_3.append(model_sim.state_median_los_acuity_3[-1])
        simulation_median_los_acuity_4.append(model_sim.state_median_los_acuity_4[-1])
        simulation_median_los_acuity_5.append(model_sim.state_median_los_acuity_5[-1])
        simulation_median_los_disposition_home.append(model_sim.state_median_los_disposition_home[-1])
        simulation_median_los_disposition_ward.append(model_sim.state_median_los_disposition_ward[-1])
        simulation_median_los_disposition_icu.append(model_sim.state_median_los_disposition_icu[-1])

        simulation_fixed_arrival.append(model_sim.da_param_arrival)
        simulation_fixed_acuity.append(model_sim.da_param_acuity)
        simulation_fixed_admission.append(model_sim.da_param_disposition)

    particles_model = np.array(particles_model)

    state_dict = {'patient_cnt': simulation_patient_cnt,
                  'patient_cnt_acuity_1': simulation_patient_cnt_acuity_1,
                  'patient_cnt_acuity_2': simulation_patient_cnt_acuity_2,
                  'patient_cnt_acuity_3': simulation_patient_cnt_acuity_3,
                  'patient_cnt_acuity_4': simulation_patient_cnt_acuity_4,
                  'patient_cnt_acuity_5': simulation_patient_cnt_acuity_5,
                  'patient_cnt_disposition_home': simulation_patient_cnt_disposition_home,
                  'patient_cnt_disposition_ward': simulation_patient_cnt_disposition_ward,
                  'patient_cnt_disposition_icu': simulation_patient_cnt_disposition_icu,
                  'median_los': simulation_median_los,
                  'median_los_acuity_1': simulation_median_los_acuity_1,
                  'median_los_acuity_2': simulation_median_los_acuity_2,
                  'median_los_acuity_3': simulation_median_los_acuity_3,
                  'median_los_acuity_4': simulation_median_los_acuity_4,
                  'median_los_acuity_5': simulation_median_los_acuity_5,
                  'median_los_disposition_home': simulation_median_los_disposition_home,
                  'median_los_disposition_ward': simulation_median_los_disposition_ward,
                  'median_los_disposition_icu': simulation_median_los_disposition_icu}

    params_dict = {'param_arrivals': simulation_param_arrivals,
                   'param_acuity': simulation_param_acuity,
                   'param_admitted': simulation_param_admitted,
                   'param_disposition': simulation_param_disposition,
                   'fixed_arrival': simulation_fixed_arrival,
                   'fixed_acuity': simulation_fixed_acuity,
                   'fixed_admission': simulation_fixed_admission}

    return particles_model, state_dict, params_dict

def get_predictive_intervals(data, out_type=0):

    if out_type == 0:
        return np.mean(data), np.percentile(data, 2.5), np.percentile(data, 97.5)
    else:
        return np.mean(data, axis=0), np.percentile(data, 2.5, axis=0), np.percentile(data, 97.5, axis=0)

def run_experiment(params):
    simulation_type = params['simulation_type']

    if 'real' in simulation_type:
        no_iterations = params['no_iteration']

        results_list = []
        for iter_idx in range(no_iterations):
            results = single_sample(params)
            results_list.append(results)

        return results_list

    elif 'simulation' in simulation_type:
        # Get target values
        validation_instance_path = params['reference_real']
        with open(f'{validation_instance_path}/validation_end_instance.pkl', 'rb') as file:
            model_true = pickle.load(file)

        true_state_time = model_true.state_time
        true_patient_cnt = model_true.state_patient_cnt
        true_median_los = model_true.state_median_los

        true_patient_cnt_acuity_1 = model_true.state_patient_cnt_acuity_1
        true_patient_cnt_acuity_2 = model_true.state_patient_cnt_acuity_2
        true_patient_cnt_acuity_3 = model_true.state_patient_cnt_acuity_3
        true_patient_cnt_acuity_4 = model_true.state_patient_cnt_acuity_4
        true_patient_cnt_acuity_5 = model_true.state_patient_cnt_acuity_5
        true_patient_cnt_disposition_home = model_true.state_patient_cnt_disposition_home
        true_patient_cnt_disposition_ward = model_true.state_patient_cnt_disposition_ward
        true_patient_cnt_disposition_icu = model_true.state_patient_cnt_disposition_icu

        true_median_los_acuity_1 = model_true.state_median_los_acuity_1
        true_median_los_acuity_2 = model_true.state_median_los_acuity_2
        true_median_los_acuity_3 = model_true.state_median_los_acuity_3
        true_median_los_acuity_4 = model_true.state_median_los_acuity_4
        true_median_los_acuity_5 = model_true.state_median_los_acuity_5
        true_median_los_disposition_home = model_true.state_median_los_disposition_home
        true_median_los_disposition_ward = model_true.state_median_los_disposition_ward
        true_median_los_disposition_icu = model_true.state_median_los_disposition_icu

        target_dict = {'state_time': true_state_time,
                       'patient_cnt': true_patient_cnt,
                       'patient_cnt_acuity_1': true_patient_cnt_acuity_1,
                       'patient_cnt_acuity_2': true_patient_cnt_acuity_2,
                       'patient_cnt_acuity_3': true_patient_cnt_acuity_3,
                       'patient_cnt_acuity_4': true_patient_cnt_acuity_4,
                       'patient_cnt_acuity_5': true_patient_cnt_acuity_5,
                       'patient_cnt_disposition_home': true_patient_cnt_disposition_home,
                       'patient_cnt_disposition_ward': true_patient_cnt_disposition_ward,
                       'patient_cnt_disposition_icu': true_patient_cnt_disposition_icu,
                       'median_los': true_median_los,
                       'median_los_acuity_1': true_median_los_acuity_1,
                       'median_los_acuity_2': true_median_los_acuity_2,
                       'median_los_acuity_3': true_median_los_acuity_3,
                       'median_los_acuity_4': true_median_los_acuity_4,
                       'median_los_acuity_5': true_median_los_acuity_5,
                       'median_los_disposition_home': true_median_los_disposition_home,
                       'median_los_disposition_ward': true_median_los_disposition_ward,
                       'median_los_disposition_icu': true_median_los_disposition_icu}

        # Create model instance
        no_particles = params['no_particles']
        number_of_days = params['period_validation']
        da_hours = params['da_period'] # 24 * number_of_days
        da_per_day = 24 // da_hours
        longer_forecasting = da_per_day * 3 - 1 # 3-day forecasts minus the first forecast

        if 'non' in simulation_type:
            output_folder = params['output_folder']
            variance_init_arrival = params['variance_init_arrival']
            variance_resample_arrival = params['variance_resample_arrival']
            variance_init_acuity = params['variance_init_acuity']
            variance_resample_acuity = params['variance_resample_acuity']
            variance_init_disposition = params['variance_init_disposition']
            variance_resample_disposition = params['variance_resample_disposition']
            temp_folder = f'{output_folder}_{variance_init_arrival}_{variance_resample_arrival}_{variance_init_acuity}_{variance_resample_acuity}'
            if not os.path.isdir(temp_folder):
                os.makedirs(temp_folder)

            # For non-DA
            particles_model, state_dict, params_dict = initialise_particles(no_particles, validation_instance_path)

            # Reset model parameters
            for model_idx in particles_model:
                model_idx.observation_noise = params['observation_noise']

            # Reset model parameters
            if '_h' in params['simulation_type']:
                path_cohort_frequency = params['path_cohort_frequency']
                for model_idx in particles_model:
                    model_idx.period_validation = params['period_validation']
                    model_idx.increase_arrival = params['increase_arrival']
                    model_idx.increase_acuity = params['increase_acuity']
                    model_idx.increase_retrospective = params['increase_retrospective']
                    model_idx.increase_type = params['increase_type']

                    model_idx.df_frequency_subcohort_increased = pd.read_csv(f'{path_cohort_frequency}/frequency_groupname_{model_idx.increase_type}_{model_idx.increase_retrospective}.csv', index_col='acuity').sort_values(['acuity']).reset_index()

                    model_idx.df_frequency_subcohort_increased['groupname'] = model_idx.df_frequency_subcohort_increased['acuity'].astype(str) + '-' + model_idx.df_frequency_subcohort_increased['disposition'].astype(str) + '-' + model_idx.df_frequency_subcohort_increased['complexity'].astype(str)

                    model_idx.dict_frequency_per_acuity_increased = {}
                    for acuity_val, disp_val, aecc_val, per_val in zip(model_idx.df_frequency_subcohort_increased['acuity'], model_idx.df_frequency_subcohort_increased['disposition'], model_idx.df_frequency_subcohort_increased['complexity'], model_idx.df_frequency_subcohort_increased['percent']):
                        acuity_val = str(acuity_val)
                        if acuity_val not in model_idx.dict_frequency_per_acuity_increased.keys():
                            model_idx.dict_frequency_per_acuity_increased[acuity_val] = {}

                        grp_val = disp_val + '-' + aecc_val
                        model_idx.dict_frequency_per_acuity_increased[acuity_val][grp_val] = per_val

            output_dict_all = {}
            for key in state_dict.keys():
                output_dict_all[key] = [state_dict[key]]

            for key in params_dict.keys():
                output_dict_all[key] = [params_dict[key]]

            longer_output_dict_all = {}
            for key in state_dict.keys():
                longer_output_dict_all[key] = []

            exec_time_list = []
            for da_idx in range(1,da_per_day*number_of_days+1):
                start_time = time.time()

                # For predictions across models
                predicted_dict = {}
                for key in list(state_dict.keys()) + list(params_dict.keys()):
                    predicted_dict[key] = []

                for model_idx in particles_model:
                    particle_dict = {}
                    for key in list(state_dict.keys()) + list(params_dict.keys()):
                        particle_dict[key] = []

                    for step_idx in range(60*da_hours):
                        model_idx.step()

                        if model_idx.schedule.time % 60 == 0:
                            particle_dict['patient_cnt'].append(model_idx.state_patient_cnt[-1])
                            particle_dict['median_los'].append(model_idx.state_median_los[-1])

                            particle_dict['param_arrivals'].append(model_idx.parameter_hourly_arrivals[-1])
                            particle_dict['param_acuity'].append(model_idx.parameter_higher_acuity[-1])
                            particle_dict['param_admitted'].append(model_idx.parameter_admitted_patients[-1])
                            particle_dict['param_disposition'].append(model_idx.parameter_hourly_disposition[-1])

                            particle_dict['patient_cnt_acuity_1'].append(model_idx.state_patient_cnt_acuity_1[-1])
                            particle_dict['patient_cnt_acuity_2'].append(model_idx.state_patient_cnt_acuity_2[-1])
                            particle_dict['patient_cnt_acuity_3'].append(model_idx.state_patient_cnt_acuity_3[-1])
                            particle_dict['patient_cnt_acuity_4'].append(model_idx.state_patient_cnt_acuity_4[-1])
                            particle_dict['patient_cnt_acuity_5'].append(model_idx.state_patient_cnt_acuity_5[-1])
                            particle_dict['patient_cnt_disposition_home'].append(model_idx.state_patient_cnt_disposition_home[-1])
                            particle_dict['patient_cnt_disposition_ward'].append(model_idx.state_patient_cnt_disposition_ward[-1])
                            particle_dict['patient_cnt_disposition_icu'].append(model_idx.state_patient_cnt_disposition_icu[-1])

                            particle_dict['median_los_acuity_1'].append(model_idx.state_median_los_acuity_1[-1])
                            particle_dict['median_los_acuity_2'].append(model_idx.state_median_los_acuity_2[-1])
                            particle_dict['median_los_acuity_3'].append(model_idx.state_median_los_acuity_3[-1])
                            particle_dict['median_los_acuity_4'].append(model_idx.state_median_los_acuity_4[-1])
                            particle_dict['median_los_acuity_5'].append(model_idx.state_median_los_acuity_5[-1])
                            particle_dict['median_los_disposition_home'].append(model_idx.state_median_los_disposition_home[-1])
                            particle_dict['median_los_disposition_ward'].append(model_idx.state_median_los_disposition_ward[-1])
                            particle_dict['median_los_disposition_icu'].append(model_idx.state_median_los_disposition_icu[-1])

                            particle_dict['fixed_arrival'].append(model_idx.da_param_arrival)
                            particle_dict['fixed_acuity'].append(model_idx.da_param_acuity)
                            particle_dict['fixed_admission'].append(model_idx.da_param_disposition)

                    for key in predicted_dict.keys():
                        predicted_dict[key].append(particle_dict[key])

                # Convert to predictions across time
                converted_dict = {}
                for attr, models in predicted_dict.items():
                    # Transpose the list of models (zip over time)
                    converted_dict[attr] = [list(step_values) for step_values in zip(*models)]

                # Estimate
                for key, val in converted_dict.items():
                    output_dict_all[key].extend(val)

                end_time = time.time()
                exec_time = end_time - start_time
                exec_time_list.append(exec_time)

                # Future forecasting
                longer_predicted_dict = {}
                for key in state_dict.keys():
                    longer_predicted_dict[key] = predicted_dict[key]

                # Create new instances of the model
                longer_particles_model = []
                for idx, model_idx in enumerate(particles_model):
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'wb') as file:
                        pickle.dump(model_idx, file)
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'rb') as file:
                        new_model_idx = pickle.load(file)
                    longer_particles_model.append(new_model_idx)
                longer_particles_model = np.array(longer_particles_model)

                for enum_idx, model_idx in enumerate(longer_particles_model):
                    particle_dict = {}
                    for key in list(state_dict.keys()) + list(params_dict.keys()):
                        particle_dict[key] = []

                    for step_idx in range(60*da_hours*longer_forecasting):  # 3 days minus the 8 hours ahead
                        model_idx.step()

                        if model_idx.schedule.time % 60 == 0:
                            particle_dict['patient_cnt'].append(model_idx.state_patient_cnt[-1])
                            particle_dict['median_los'].append(model_idx.state_median_los[-1])

                            particle_dict['param_arrivals'].append(model_idx.parameter_hourly_arrivals[-1])
                            particle_dict['param_acuity'].append(model_idx.parameter_higher_acuity[-1])
                            particle_dict['param_admitted'].append(model_idx.parameter_admitted_patients[-1])
                            particle_dict['param_disposition'].append(model_idx.parameter_hourly_disposition[-1])

                            particle_dict['patient_cnt_acuity_1'].append(model_idx.state_patient_cnt_acuity_1[-1])
                            particle_dict['patient_cnt_acuity_2'].append(model_idx.state_patient_cnt_acuity_2[-1])
                            particle_dict['patient_cnt_acuity_3'].append(model_idx.state_patient_cnt_acuity_3[-1])
                            particle_dict['patient_cnt_acuity_4'].append(model_idx.state_patient_cnt_acuity_4[-1])
                            particle_dict['patient_cnt_acuity_5'].append(model_idx.state_patient_cnt_acuity_5[-1])
                            particle_dict['patient_cnt_disposition_home'].append(model_idx.state_patient_cnt_disposition_home[-1])
                            particle_dict['patient_cnt_disposition_ward'].append(model_idx.state_patient_cnt_disposition_ward[-1])
                            particle_dict['patient_cnt_disposition_icu'].append(model_idx.state_patient_cnt_disposition_icu[-1])

                            particle_dict['median_los_acuity_1'].append(model_idx.state_median_los_acuity_1[-1])
                            particle_dict['median_los_acuity_2'].append(model_idx.state_median_los_acuity_2[-1])
                            particle_dict['median_los_acuity_3'].append(model_idx.state_median_los_acuity_3[-1])
                            particle_dict['median_los_acuity_4'].append(model_idx.state_median_los_acuity_4[-1])
                            particle_dict['median_los_acuity_5'].append(model_idx.state_median_los_acuity_5[-1])
                            particle_dict['median_los_disposition_home'].append(model_idx.state_median_los_disposition_home[-1])
                            particle_dict['median_los_disposition_ward'].append(model_idx.state_median_los_disposition_ward[-1])
                            particle_dict['median_los_disposition_icu'].append(model_idx.state_median_los_disposition_icu[-1])

                            particle_dict['fixed_arrival'].append(model_idx.da_param_arrival)
                            particle_dict['fixed_acuity'].append(model_idx.da_param_acuity)
                            particle_dict['fixed_admission'].append(model_idx.da_param_disposition)

                    for key in longer_predicted_dict.keys():
                        longer_predicted_dict[key][enum_idx].extend(particle_dict[key])

                for key, val in longer_predicted_dict.items():
                    longer_predicted_dict[key] = np.array(val)

                # Convert to predictions across time
                converted_dict_longer = {}
                for attr, models in longer_predicted_dict.items():
                    # Transpose the list of models (zip over time)
                    converted_dict_longer[attr] = [list(step_values) for step_values in zip(*models)]

                # Predict models further forward
                for key, val in converted_dict_longer.items():
                    longer_output_dict_all[key].append(val)

            results_dict = {'true_patient_cnt': target_dict['patient_cnt'],
                            'true_los': target_dict['median_los']}

            for key in output_dict_all.keys():
                results_dict[f'non_{key}'] = output_dict_all[key]

            for key in longer_output_dict_all.keys():
                results_dict[f'longer_non_{key}'] = longer_output_dict_all[key]

            shutil.rmtree(temp_folder)

            with open(f'{output_folder}/exectime.txt', 'w') as f:
                exec_in_secs = np.mean(exec_time_list)
                exec_in_mins = exec_in_secs / 60
                print(f'{exec_in_secs} seconds', file=f)
                print(f'{exec_in_mins} minutes', file=f)

            return results_dict

        elif 'da' in simulation_type:
            # For DA
            output_folder = params['output_folder']
            variance_init_arrival = params['variance_init_arrival']
            variance_resample_arrival = params['variance_resample_arrival']
            variance_init_acuity = params['variance_init_acuity']
            variance_resample_acuity = params['variance_resample_acuity']
            variance_init_disposition = params['variance_init_disposition']
            variance_resample_disposition = params['variance_resample_disposition']
            temp_folder = f'{output_folder}_{variance_init_arrival}_{variance_resample_arrival}_{variance_init_acuity}_{variance_resample_acuity}'
            if not os.path.isdir(temp_folder):
                os.makedirs(temp_folder)

            # For DA
            particles_model, state_dict, params_dict = initialise_particles(no_particles, validation_instance_path, 'da', variance_init_arrival, variance_init_acuity, variance_init_disposition)

            # Reset model parameters
            for model_idx in particles_model:
                model_idx.observation_noise = params['observation_noise']

            output_dict_all = {}
            for key in state_dict.keys():
                output_dict_all[key] = [state_dict[key]]

            for key in params_dict.keys():
                output_dict_all[key] = [params_dict[key]]

            longer_output_dict_all = {}
            for key in state_dict.keys():
                longer_output_dict_all[key] = []

            exec_time_list = []
            for da_idx in range(1,da_per_day*number_of_days+1):
                start_time = time.time()
                predicted_dict = {}
                for key in list(state_dict.keys()) + list(params_dict.keys()):
                    predicted_dict[key] = []

                state_time_list = []
                for enum_idx, model_idx in enumerate(particles_model):
                    particle_dict = {}
                    for key in list(state_dict.keys()) + list(params_dict.keys()):
                        particle_dict[key] = []

                    for step_idx in range(60*da_hours):
                        model_idx.step()

                        if model_idx.schedule.time % 60 == 0:
                            if enum_idx == 0:
                                state_time_list.append(model_idx.state_time[-1])
                            particle_dict['patient_cnt'].append(model_idx.state_patient_cnt[-1])
                            particle_dict['median_los'].append(model_idx.state_median_los[-1])

                            particle_dict['param_arrivals'].append(model_idx.parameter_hourly_arrivals[-1])
                            particle_dict['param_acuity'].append(model_idx.parameter_higher_acuity[-1])
                            particle_dict['param_admitted'].append(model_idx.parameter_admitted_patients[-1])
                            particle_dict['param_disposition'].append(model_idx.parameter_hourly_disposition[-1])

                            particle_dict['patient_cnt_acuity_1'].append(model_idx.state_patient_cnt_acuity_1[-1])
                            particle_dict['patient_cnt_acuity_2'].append(model_idx.state_patient_cnt_acuity_2[-1])
                            particle_dict['patient_cnt_acuity_3'].append(model_idx.state_patient_cnt_acuity_3[-1])
                            particle_dict['patient_cnt_acuity_4'].append(model_idx.state_patient_cnt_acuity_4[-1])
                            particle_dict['patient_cnt_acuity_5'].append(model_idx.state_patient_cnt_acuity_5[-1])
                            particle_dict['patient_cnt_disposition_home'].append(model_idx.state_patient_cnt_disposition_home[-1])
                            particle_dict['patient_cnt_disposition_ward'].append(model_idx.state_patient_cnt_disposition_ward[-1])
                            particle_dict['patient_cnt_disposition_icu'].append(model_idx.state_patient_cnt_disposition_icu[-1])

                            particle_dict['median_los_acuity_1'].append(model_idx.state_median_los_acuity_1[-1])
                            particle_dict['median_los_acuity_2'].append(model_idx.state_median_los_acuity_2[-1])
                            particle_dict['median_los_acuity_3'].append(model_idx.state_median_los_acuity_3[-1])
                            particle_dict['median_los_acuity_4'].append(model_idx.state_median_los_acuity_4[-1])
                            particle_dict['median_los_acuity_5'].append(model_idx.state_median_los_acuity_5[-1])
                            particle_dict['median_los_disposition_home'].append(model_idx.state_median_los_disposition_home[-1])
                            particle_dict['median_los_disposition_ward'].append(model_idx.state_median_los_disposition_ward[-1])
                            particle_dict['median_los_disposition_icu'].append(model_idx.state_median_los_disposition_icu[-1])

                            particle_dict['fixed_arrival'].append(model_idx.da_param_arrival)
                            particle_dict['fixed_acuity'].append(model_idx.da_param_acuity)
                            particle_dict['fixed_admission'].append(model_idx.da_param_disposition)

                    for key in predicted_dict.keys():
                        predicted_dict[key].append(particle_dict[key])

                for key, val in predicted_dict.items():
                    predicted_dict[key] = np.array(val)

                # Compute error
                particles_weight = np.ones(no_particles)

                metric_list = ['patient_cnt', 'median_los', 'patient_cnt_acuity_1', 'patient_cnt_acuity_2', 'patient_cnt_acuity_3', 'patient_cnt_acuity_4', 'patient_cnt_acuity_5', 'patient_cnt_disposition_ward', 'patient_cnt_disposition_icu', 'patient_cnt_disposition_home', 'median_los_acuity_1', 'median_los_acuity_2', 'median_los_acuity_3', 'median_los_acuity_4', 'median_los_acuity_5', 'median_los_disposition_ward', 'median_los_disposition_icu', 'median_los_disposition_home']

                # Find the indices of subset_timestamps in timestamps
                s_indices = np.where(np.isin(target_dict['state_time'], state_time_list))[0]

                for metric_val in metric_list:
                    true_state = np.array(target_dict[metric_val][s_indices[0]:s_indices[-1]+1])

                    pred_state = np.array(predicted_dict[metric_val])

                    error_val = np.mean(np.abs(pred_state - true_state), axis=1)
                    likelihood_val = np.exp(-0.5 * error_val**2)

                    particles_weight *= likelihood_val

                # Normalise
                if np.sum(particles_weight) == 0:
                    particles_weight = np.ones(no_particles)
                else:
                    particles_weight /= np.sum(particles_weight)

                assert not np.isnan(np.sum(particles_weight)), 'Sum of particles_weight is NaN'

                # Resample
                cumulative_sum = np.cumsum(particles_weight)

                # Initialize positions
                positions = (np.arange(no_particles) + np.random.uniform()) / no_particles

                # Resampling step
                indices = np.zeros(no_particles, dtype=int)
                i, j = 0, 0
                while i < no_particles:
                    if positions[i] < cumulative_sum[j]:
                        indices[i] = j
                        i += 1
                    else:
                        j += 1

                particles_model = particles_model[indices]

                new_particles_model = []
                for idx, model_idx in enumerate(particles_model):
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'wb') as file:
                        pickle.dump(model_idx, file)
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'rb') as file:
                        new_model_idx = pickle.load(file)
                    new_particles_model.append(new_model_idx)
                particles_model = np.array(new_particles_model)

                # Estimate
                new_predicted_dict = {}
                longer_predicted_dict = {}
                for key, val in predicted_dict.items():
                    new_predicted_dict[key] = val[indices]

                    if key in state_dict.keys():
                        longer_predicted_dict[key] = val[indices].tolist()

                # Convert to predictions across time
                converted_dict = {}
                for attr, models in new_predicted_dict.items():
                    # Transpose the list of models (zip over time)
                    converted_dict[attr] = [list(step_values) for step_values in zip(*models)]

                # Estimate
                for key, val in converted_dict.items():
                    output_dict_all[key].extend(val)

                end_time = time.time()
                exec_time = end_time - start_time
                exec_time_list.append(exec_time)

                # Create new instances of the model
                longer_particles_model = []
                for idx, model_idx in enumerate(particles_model):
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'wb') as file:
                        pickle.dump(model_idx, file)
                    with open(f'{temp_folder}/temp_model.pkl.gz', 'rb') as file:
                        new_model_idx = pickle.load(file)
                    longer_particles_model.append(new_model_idx)
                longer_particles_model = np.array(longer_particles_model)

                for enum_idx, model_idx in enumerate(longer_particles_model):
                    particle_dict = {}
                    for key in list(state_dict.keys()) + list(params_dict.keys()):
                        particle_dict[key] = []

                    for step_idx in range(60*da_hours*longer_forecasting):  # 3 days minus the 8 hours ahead #(3-1)):
                        model_idx.step()

                        if model_idx.schedule.time % 60 == 0:
                            particle_dict['patient_cnt'].append(model_idx.state_patient_cnt[-1])
                            particle_dict['median_los'].append(model_idx.state_median_los[-1])

                            particle_dict['param_arrivals'].append(model_idx.parameter_hourly_arrivals[-1])
                            particle_dict['param_acuity'].append(model_idx.parameter_higher_acuity[-1])
                            particle_dict['param_admitted'].append(model_idx.parameter_admitted_patients[-1])
                            particle_dict['param_disposition'].append(model_idx.parameter_hourly_disposition[-1])

                            particle_dict['patient_cnt_acuity_1'].append(model_idx.state_patient_cnt_acuity_1[-1])
                            particle_dict['patient_cnt_acuity_2'].append(model_idx.state_patient_cnt_acuity_2[-1])
                            particle_dict['patient_cnt_acuity_3'].append(model_idx.state_patient_cnt_acuity_3[-1])
                            particle_dict['patient_cnt_acuity_4'].append(model_idx.state_patient_cnt_acuity_4[-1])
                            particle_dict['patient_cnt_acuity_5'].append(model_idx.state_patient_cnt_acuity_5[-1])
                            particle_dict['patient_cnt_disposition_home'].append(model_idx.state_patient_cnt_disposition_home[-1])
                            particle_dict['patient_cnt_disposition_ward'].append(model_idx.state_patient_cnt_disposition_ward[-1])
                            particle_dict['patient_cnt_disposition_icu'].append(model_idx.state_patient_cnt_disposition_icu[-1])

                            particle_dict['median_los_acuity_1'].append(model_idx.state_median_los_acuity_1[-1])
                            particle_dict['median_los_acuity_2'].append(model_idx.state_median_los_acuity_2[-1])
                            particle_dict['median_los_acuity_3'].append(model_idx.state_median_los_acuity_3[-1])
                            particle_dict['median_los_acuity_4'].append(model_idx.state_median_los_acuity_4[-1])
                            particle_dict['median_los_acuity_5'].append(model_idx.state_median_los_acuity_5[-1])
                            particle_dict['median_los_disposition_home'].append(model_idx.state_median_los_disposition_home[-1])
                            particle_dict['median_los_disposition_ward'].append(model_idx.state_median_los_disposition_ward[-1])
                            particle_dict['median_los_disposition_icu'].append(model_idx.state_median_los_disposition_icu[-1])

                            particle_dict['fixed_arrival'].append(model_idx.da_param_arrival)
                            particle_dict['fixed_acuity'].append(model_idx.da_param_acuity)
                            particle_dict['fixed_admission'].append(model_idx.da_param_disposition)

                    for key in longer_predicted_dict.keys():
                        longer_predicted_dict[key][enum_idx].extend(particle_dict[key])

                # Convert to predictions across time
                converted_dict_longer = {}
                for attr, models in longer_predicted_dict.items():
                    # Transpose the list of models (zip over time)
                    converted_dict_longer[attr] = [list(step_values) for step_values in zip(*models)]

                # Predict models further forward
                for key, val in converted_dict_longer.items():
                    longer_output_dict_all[key].append(val)

                # Add noise
                for model_idx in particles_model:
                    seed = os.getpid() + np.random.randint(0, 2**31)
                    model_idx.reset_randomizer(seed)

                    # Arrival rate
                    new_hourly_arrival_rate, sampled_arrival = get_noisy_arrival_rate(model_idx, variance_resample_arrival)
                    model_idx.hourly_arrival_rate = new_hourly_arrival_rate

                    # High acuity
                    new_df_frequency_acuity, sampled_acuity = get_noisy_higher_acuity(model_idx, variance_resample_acuity)
                    model_idx.df_frequency_acuity = new_df_frequency_acuity

                    # Admitted patients
                    new_df_frequency_subcohort, sampled_disposition = get_noisy_admitted_patients(model_idx, variance_resample_disposition)
                    model_idx.df_frequency_subcohort = new_df_frequency_subcohort

                    model_idx.da_param_arrival = sampled_arrival
                    model_idx.da_param_acuity = sampled_acuity
                    model_idx.da_param_disposition = sampled_disposition

            results_dict = {'true_patient_cnt': target_dict['patient_cnt'],
                            'true_los': target_dict['median_los']}

            for key in output_dict_all.keys():
                results_dict[f'da_{key}'] = output_dict_all[key]

            for key in longer_output_dict_all.keys():
                results_dict[f'longer_da_{key}'] = longer_output_dict_all[key]

            shutil.rmtree(temp_folder)

            with open(f'{output_folder}/exectime.txt', 'w') as f:
                exec_in_secs = np.mean(exec_time_list)
                exec_in_mins = exec_in_secs / 60
                print(f'{exec_in_secs} seconds', file=f)
                print(f'{exec_in_mins} minutes', file=f)

            return results_dict
